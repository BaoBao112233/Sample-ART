"""
Core ART Framework Analysis
===========================

Phân tích chi tiết về kiến trúc và cơ chế hoạt động của Agent Reinforcement Trainer.

Author: Master AI Engineer  
Date: November 2025
"""

from typing import Dict, List, Any, Optional, Protocol
from dataclasses import dataclass
from enum import Enum
import numpy as np
from abc import ABC, abstractmethod


class TrainingPhase(Enum):
    """Các giai đoạn trong training loop."""
    INFERENCE = "inference"
    REWARD_ASSIGNMENT = "reward_assignment"
    TRAINING = "training"
    CHECKPOINT = "checkpoint"


@dataclass
class ARTConfig:
    """Configuration cho ART training."""
    
    # Model configuration
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    model_name: str = "art-agent"
    project_name: str = "art-training"
    
    # Training hyperparameters
    learning_rate: float = 1e-5
    batch_size: int = 8
    num_epochs: int = 10
    gradient_accumulation_steps: int = 1
    
    # GRPO specific parameters
    grpo_beta: float = 0.1           # KL divergence coefficient
    grpo_gamma: float = 0.99         # Discount factor
    grpo_lambda: float = 0.95        # GAE lambda
    clip_ratio: float = 0.2          # PPO clip ratio
    
    # Training stability
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    save_steps: int = 500
    eval_steps: int = 100
    
    # Infrastructure
    use_lora: bool = True
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.1


class RewardFunction(Protocol):
    """Protocol cho reward functions."""
    
    def calculate_reward(self, trajectory: Any) -> float:
        """Tính reward cho một trajectory."""
        ...
    
    def batch_calculate_rewards(self, trajectories: List[Any]) -> List[float]:
        """Tính rewards cho batch trajectories."""
        ...


class ARTTrajectory:
    """
    Represents một trajectory trong ART training.
    
    Trajectory bao gồm:
    - Sequence of messages (system, user, assistant)
    - Action space information
    - Reward signals
    - Metadata cho analysis
    """
    
    def __init__(self):
        self.messages: List[Dict[str, str]] = []
        self.actions: List[str] = []
        self.rewards: List[float] = []
        self.cumulative_reward: float = 0.0
        self.metadata: Dict[str, Any] = {}
        self.timestamp: float = 0.0
        
    def add_message(self, role: str, content: str, action: Optional[str] = None):
        """Thêm message vào trajectory."""
        self.messages.append({"role": role, "content": content})
        if action:
            self.actions.append(action)
    
    def set_reward(self, reward: float):
        """Set final reward cho trajectory."""
        self.cumulative_reward = reward
        self.rewards.append(reward)
    
    def get_conversation_length(self) -> int:
        """Lấy độ dài conversation."""
        return len(self.messages)
    
    def get_token_count(self) -> int:
        """Estimate token count (simplified)."""
        total_text = " ".join([msg["content"] for msg in self.messages])
        return len(total_text.split()) * 1.3  # Rough approximation


class GRPOAlgorithm:
    """
    Generalized Reward Policy Optimization Implementation.
    
    GRPO là thuật toán RL được sử dụng trong ART, kết hợp:
    - Policy Gradient methods
    - Advantage estimation
    - KL divergence regularization
    - Value function learning
    """
    
    def __init__(self, config: ARTConfig):
        self.config = config
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
        self.kl_divergences: List[float] = []
        
    def compute_advantages(self, rewards: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Tính Generalized Advantage Estimation (GAE).
        
        GAE combines bias-variance tradeoff:
        - Lower lambda: lower variance, higher bias
        - Higher lambda: higher variance, lower bias
        """
        advantages = np.zeros_like(rewards)
        last_gae_lambda = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.config.grpo_gamma * next_value - values[t]
            advantages[t] = last_gae_lambda = delta + self.config.grpo_gamma * self.config.grpo_lambda * last_gae_lambda
        
        return advantages
    
    def compute_policy_loss(self, 
                          log_probs_old: np.ndarray,
                          log_probs_new: np.ndarray, 
                          advantages: np.ndarray) -> float:
        """
        Tính PPO-style policy loss với clipping.
        
        Prevents large policy updates that could destabilize training.
        """
        # Probability ratios
        ratios = np.exp(log_probs_new - log_probs_old)
        
        # Clipped objective
        clip_adv = np.clip(ratios, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages
        policy_loss = -np.mean(np.minimum(ratios * advantages, clip_adv))
        
        return policy_loss
    
    def compute_kl_divergence(self, 
                            log_probs_old: np.ndarray,
                            log_probs_new: np.ndarray) -> float:
        """Tính KL divergence giữa old và new policies."""
        kl_div = np.mean(log_probs_old - log_probs_new)
        return kl_div
    
    def compute_value_loss(self, 
                          values_pred: np.ndarray,
                          values_target: np.ndarray) -> float:
        """Tính value function loss."""
        return np.mean((values_pred - values_target) ** 2)
    
    def training_step(self, batch_data: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Thực hiện một bước training với GRPO.
        
        Args:
            batch_data: Dict containing:
                - rewards: Array of trajectory rewards
                - log_probs_old: Old policy log probabilities
                - log_probs_new: New policy log probabilities  
                - values: Value function estimates
        
        Returns:
            Dict of training metrics
        """
        rewards = batch_data["rewards"]
        log_probs_old = batch_data["log_probs_old"]
        log_probs_new = batch_data["log_probs_new"]
        values = batch_data["values"]
        
        # Compute advantages
        advantages = self.compute_advantages(rewards, values)
        
        # Normalize advantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # Compute losses
        policy_loss = self.compute_policy_loss(log_probs_old, log_probs_new, advantages)
        value_loss = self.compute_value_loss(values, rewards)
        kl_div = self.compute_kl_divergence(log_probs_old, log_probs_new)
        
        # Total loss with KL penalty
        total_loss = policy_loss + 0.5 * value_loss + self.config.grpo_beta * kl_div
        
        # Store metrics
        self.policy_losses.append(policy_loss)
        self.value_losses.append(value_loss)
        self.kl_divergences.append(kl_div)
        
        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "kl_divergence": kl_div,
            "total_loss": total_loss,
            "advantages_mean": np.mean(advantages),
            "advantages_std": np.std(advantages)
        }


class ARTInferenceEngine:
    """
    ART Inference Engine quản lý việc generate responses từ model.
    
    Features:
    - vLLM integration cho high-throughput inference
    - LoRA adapter management
    - Batch processing
    - Token-level logging cho reward calculation
    """
    
    def __init__(self, config: ARTConfig):
        self.config = config
        self.current_checkpoint = 0
        self.generation_history: List[Dict] = []
        
    def generate_response(self, 
                         messages: List[Dict[str, str]], 
                         **generation_kwargs) -> Dict[str, Any]:
        """
        Generate response từ model.
        
        Returns comprehensive generation info for reward calculation.
        """
        # Mock implementation - trong thực tế sẽ call vLLM
        response_text = self._mock_model_generation(messages)
        
        generation_info = {
            "response": response_text,
            "input_tokens": sum(len(msg["content"].split()) for msg in messages),
            "output_tokens": len(response_text.split()),
            "generation_time": 0.5,  # Mock timing
            "checkpoint_id": self.current_checkpoint,
            "log_probs": np.random.random(len(response_text.split())),  # Mock log probs
        }
        
        self.generation_history.append(generation_info)
        return generation_info
    
    def _mock_model_generation(self, messages: List[Dict[str, str]]) -> str:
        """Mock model generation cho demo."""
        last_message = messages[-1]["content"] if messages else ""
        
        if "search" in last_message.lower():
            return "I'll search for the requested information using the available tools."
        elif "analyze" in last_message.lower():
            return "Let me analyze the data and provide insights based on the criteria."
        else:
            return "I understand your request and will help you accomplish this task."
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        self.current_checkpoint += 1
        print(f"Loaded checkpoint: {checkpoint_path}")
    
    def save_checkpoint(self, checkpoint_path: str):
        """Save current model state."""
        print(f"Saved checkpoint to: {checkpoint_path}")


class ARTTrainingOrchestrator:
    """
    Main orchestrator cho ART training process.
    
    Quản lý coordination giữa:
    - Inference engine
    - Reward calculation
    - GRPO training
    - Checkpoint management
    """
    
    def __init__(self, 
                 config: ARTConfig,
                 reward_function: RewardFunction,
                 inference_engine: ARTInferenceEngine):
        self.config = config
        self.reward_function = reward_function
        self.inference_engine = inference_engine
        self.grpo_algorithm = GRPOAlgorithm(config)
        
        # Training state
        self.training_step = 0
        self.current_epoch = 0
        self.trajectories_collected = 0
        
        # Metrics tracking
        self.training_metrics: List[Dict[str, float]] = []
        self.reward_history: List[float] = []
        
    def collect_trajectories(self, 
                           tasks: List[str], 
                           num_rollouts_per_task: int = 1) -> List[ARTTrajectory]:
        """
        Collect trajectories cho training.
        
        Phase 1 của training loop: Inference
        """
        trajectories = []
        
        for task in tasks:
            for rollout in range(num_rollouts_per_task):
                trajectory = ARTTrajectory()
                
                # System message
                trajectory.add_message("system", "You are a helpful AI assistant.")
                
                # User task
                trajectory.add_message("user", task)
                
                # Generate response
                messages = trajectory.messages
                generation_info = self.inference_engine.generate_response(messages)
                
                # Add assistant response
                trajectory.add_message("assistant", generation_info["response"])
                
                # Calculate reward
                reward = self.reward_function.calculate_reward(trajectory)
                trajectory.set_reward(reward)
                
                # Add metadata
                trajectory.metadata.update({
                    "task": task,
                    "rollout": rollout,
                    "generation_info": generation_info
                })
                
                trajectories.append(trajectory)
                self.trajectories_collected += 1
        
        return trajectories
    
    def prepare_training_batch(self, trajectories: List[ARTTrajectory]) -> Dict[str, np.ndarray]:
        """
        Prepare batch data cho GRPO training.
        
        Convert trajectories thành format phù hợp cho training.
        """
        batch_size = len(trajectories)
        
        # Extract data
        rewards = np.array([t.cumulative_reward for t in trajectories])
        
        # Mock log probabilities (trong thực tế sẽ extract từ model)
        log_probs_old = np.random.random(batch_size)
        log_probs_new = np.random.random(batch_size)
        values = np.random.random(batch_size)
        
        return {
            "rewards": rewards,
            "log_probs_old": log_probs_old,
            "log_probs_new": log_probs_new,
            "values": values
        }
    
    def training_step_grpo(self, trajectories: List[ARTTrajectory]) -> Dict[str, float]:
        """
        Thực hiện một bước training với GRPO.
        
        Phase 2 của training loop: Training
        """
        # Prepare batch
        batch_data = self.prepare_training_batch(trajectories)
        
        # GRPO training step
        training_metrics = self.grpo_algorithm.training_step(batch_data)
        
        # Update training state
        self.training_step += 1
        
        # Store metrics
        self.training_metrics.append(training_metrics)
        self.reward_history.extend([t.cumulative_reward for t in trajectories])
        
        # Add step info
        training_metrics.update({
            "training_step": self.training_step,
            "epoch": self.current_epoch,
            "trajectories_processed": len(trajectories),
            "avg_reward": np.mean([t.cumulative_reward for t in trajectories])
        })
        
        return training_metrics
    
    async def run_training_loop(self, 
                              tasks: List[str], 
                              num_epochs: int = None) -> Dict[str, Any]:
        """
        Main training loop implementation.
        
        Kết hợp tất cả phases:
        1. Inference: Collect trajectories
        2. Reward Assignment: Calculate rewards  
        3. Training: Update model với GRPO
        4. Checkpoint: Save progress
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
            
        print(f"🚀 Starting ART Training Loop")
        print(f"   Tasks: {len(tasks)}")
        print(f"   Epochs: {num_epochs}")
        print(f"   Batch size: {self.config.batch_size}")
        print("-" * 50)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            print(f"\n📊 Epoch {epoch + 1}/{num_epochs}")
            
            # Phase 1: Inference - Collect trajectories
            print("   🔄 Collecting trajectories...")
            trajectories = self.collect_trajectories(tasks, num_rollouts_per_task=2)
            
            # Batch processing
            for batch_start in range(0, len(trajectories), self.config.batch_size):
                batch_end = min(batch_start + self.config.batch_size, len(trajectories))
                batch_trajectories = trajectories[batch_start:batch_end]
                
                # Phase 2: Training - Update model
                print(f"   🎯 Training on batch {batch_start//self.config.batch_size + 1}...")
                training_metrics = self.training_step_grpo(batch_trajectories)
                
                # Log metrics
                print(f"      Policy Loss: {training_metrics['policy_loss']:.4f}")
                print(f"      Value Loss: {training_metrics['value_loss']:.4f}")
                print(f"      KL Divergence: {training_metrics['kl_divergence']:.4f}")
                print(f"      Avg Reward: {training_metrics['avg_reward']:.4f}")
            
            # Phase 3: Checkpoint
            if (epoch + 1) % 2 == 0:
                print("   💾 Saving checkpoint...")
                checkpoint_path = f"checkpoint_epoch_{epoch + 1}"
                self.inference_engine.save_checkpoint(checkpoint_path)
        
        # Final metrics
        final_metrics = {
            "total_epochs": num_epochs,
            "total_training_steps": self.training_step,
            "total_trajectories": self.trajectories_collected,
            "final_avg_reward": np.mean(self.reward_history[-10:]) if self.reward_history else 0.0,
            "best_reward": max(self.reward_history) if self.reward_history else 0.0,
            "training_metrics": self.training_metrics[-5:]  # Last 5 steps
        }
        
        print(f"\n🎉 Training completed!")
        print(f"   Total steps: {final_metrics['total_training_steps']}")
        print(f"   Total trajectories: {final_metrics['total_trajectories']}")
        print(f"   Final avg reward: {final_metrics['final_avg_reward']:.4f}")
        print(f"   Best reward: {final_metrics['best_reward']:.4f}")
        
        return final_metrics


# Factory functions
def create_art_config(base_model: str = "Qwen/Qwen2.5-7B-Instruct") -> ARTConfig:
    """Factory function tạo ART config với defaults."""
    return ARTConfig(base_model=base_model)


def create_inference_engine(config: ARTConfig) -> ARTInferenceEngine:
    """Factory function tạo inference engine."""
    return ARTInferenceEngine(config)


def create_training_orchestrator(config: ARTConfig, 
                               reward_function: RewardFunction) -> ARTTrainingOrchestrator:
    """Factory function tạo training orchestrator."""
    inference_engine = create_inference_engine(config)
    return ARTTrainingOrchestrator(config, reward_function, inference_engine)
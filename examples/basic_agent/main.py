"""
Basic Agent Reinforcement Trainer Example
==========================================

Ví dụ cơ bản về cách sử dụng ART để train một agent đơn giản
thực hiện task question-answering với reward dựa trên độ chính xác.

Author: Master AI Engineer
Date: November 2025
"""

import asyncio
import json
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

# ART imports (giả lập interface dựa trên documentation)
try:
    from art import TrainableModel, Trajectory, ServerlessBackend
    from art.client import ARTClient
    from art.rewards import BaseReward
except ImportError:
    # Fallback implementation cho demo
    print("ART not installed, using mock implementation")


@dataclass
class Message:
    """Đại diện cho một message trong conversation."""
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: Optional[float] = None


@dataclass
class TrajectoryData:
    """Dữ liệu trajectory cho một episode training."""
    messages: List[Message]
    reward: float
    metadata: Dict[str, Any]
    episode_id: str


class MockTrainableModel:
    """Mock implementation của TrainableModel cho demo."""
    
    def __init__(self, project: str, name: str, base_model: str):
        self.project = project
        self.name = name
        self.base_model = base_model
        self.current_checkpoint = 0
        
    def register(self, backend):
        """Đăng ký model với backend."""
        print(f"Registered model {self.name} with backend")
        
    async def complete(self, messages: List[Message], **kwargs) -> str:
        """Tạo completion từ messages."""
        # Simulation of model response
        last_message = messages[-1].content if messages else ""
        
        # Simple rule-based responses for demo
        if "capital" in last_message.lower():
            capitals = {
                "france": "Paris", "germany": "Berlin", "japan": "Tokyo",
                "italy": "Rome", "spain": "Madrid", "vietnam": "Hanoi"
            }
            for country, capital in capitals.items():
                if country in last_message.lower():
                    return f"The capital of {country.title()} is {capital}."
            return "I'm not sure about that capital."
            
        elif "math" in last_message.lower() or any(op in last_message for op in ["+", "-", "*", "/"]):
            try:
                # Simple math evaluation (unsafe in production!)
                import re
                numbers = re.findall(r'\d+', last_message)
                if len(numbers) >= 2:
                    a, b = int(numbers[0]), int(numbers[1])
                    if "+" in last_message:
                        return f"{a} + {b} = {a + b}"
                    elif "*" in last_message:
                        return f"{a} * {b} = {a * b}"
                return "I can help with basic math operations."
            except:
                return "I couldn't solve that math problem."
                
        else:
            return "I'm learning to answer questions better through reinforcement learning!"


class QuestionAnsweringReward:
    """Reward function cho question-answering task."""
    
    def __init__(self):
        self.qa_pairs = [
            {"question": "What is the capital of France?", "answer": "Paris"},
            {"question": "What is the capital of Germany?", "answer": "Berlin"},
            {"question": "What is the capital of Japan?", "answer": "Tokyo"},
            {"question": "What is 5 + 3?", "answer": "8"},
            {"question": "What is 7 * 4?", "answer": "28"},
        ]
    
    def calculate_reward(self, trajectory: TrajectoryData) -> float:
        """Tính reward dựa trên độ chính xác của câu trả lời."""
        if len(trajectory.messages) < 2:
            return 0.0
            
        question = trajectory.messages[-2].content  # User question
        answer = trajectory.messages[-1].content    # Assistant answer
        
        # Tìm expected answer
        expected_answer = None
        for qa in self.qa_pairs:
            if qa["question"].lower() in question.lower():
                expected_answer = qa["answer"]
                break
        
        if not expected_answer:
            # Reward neutral cho unknown questions
            return 0.1
            
        # Tính similarity score
        if expected_answer.lower() in answer.lower():
            return 1.0  # Perfect match
        elif any(word in answer.lower() for word in expected_answer.lower().split()):
            return 0.5  # Partial match
        else:
            return -0.5  # Wrong answer


class BasicAgentTrainer:
    """Main trainer class cho basic agent."""
    
    def __init__(self, model_config: Dict[str, Any]):
        self.model_config = model_config
        self.model = MockTrainableModel(
            project=model_config["project"],
            name=model_config["name"],
            base_model=model_config["base_model"]
        )
        self.reward_function = QuestionAnsweringReward()
        self.trajectories: List[TrajectoryData] = []
        
        # Training parameters
        self.num_episodes = model_config.get("num_episodes", 50)
        self.batch_size = model_config.get("batch_size", 8)
        self.learning_rate = model_config.get("learning_rate", 1e-5)
        
        # Metrics tracking
        self.episode_rewards = []
        self.training_history = []
        
    async def run_episode(self, episode_id: str) -> TrajectoryData:
        """Chạy một episode và thu thập trajectory."""
        
        # Sample random question
        qa_pair = random.choice(self.reward_function.qa_pairs)
        question = qa_pair["question"]
        
        # Tạo conversation
        messages = [
            Message(role="system", content="You are a helpful AI assistant."),
            Message(role="user", content=question)
        ]
        
        # Generate response
        response = await self.model.complete(messages)
        messages.append(Message(role="assistant", content=response))
        
        # Tạo trajectory
        trajectory = TrajectoryData(
            messages=messages,
            reward=0.0,  # Will be calculated later
            metadata={"episode_id": episode_id, "question_type": "qa"},
            episode_id=episode_id
        )
        
        # Tính reward
        trajectory.reward = self.reward_function.calculate_reward(trajectory)
        
        return trajectory
    
    async def collect_batch(self, batch_size: int) -> List[TrajectoryData]:
        """Thu thập một batch trajectories."""
        trajectories = []
        
        for i in range(batch_size):
            episode_id = f"episode_{len(self.trajectories) + i}"
            trajectory = await self.run_episode(episode_id)
            trajectories.append(trajectory)
            
        return trajectories
    
    def simulate_training_step(self, trajectories: List[TrajectoryData]) -> Dict[str, float]:
        """Simulate một bước training với GRPO."""
        
        # Tính average reward
        avg_reward = sum(t.reward for t in trajectories) / len(trajectories)
        
        # Simulate training metrics
        training_metrics = {
            "avg_reward": avg_reward,
            "policy_loss": random.uniform(0.1, 0.5),  # Mock loss
            "value_loss": random.uniform(0.05, 0.3),  # Mock loss
            "kl_divergence": random.uniform(0.01, 0.1),  # Mock KL
            "learning_rate": self.learning_rate
        }
        
        # Log training step
        logging.info(f"Training step completed - Avg Reward: {avg_reward:.3f}")
        
        return training_metrics
    
    async def train(self) -> Dict[str, Any]:
        """Main training loop."""
        
        print(f"🚀 Starting training for {self.model.name}")
        print(f"Episodes: {self.num_episodes}, Batch size: {self.batch_size}")
        print("-" * 50)
        
        for episode in range(0, self.num_episodes, self.batch_size):
            batch_size = min(self.batch_size, self.num_episodes - episode)
            
            # 1. Inference Phase: Collect trajectories
            print(f"📊 Episode {episode + 1}-{episode + batch_size}: Collecting trajectories...")
            batch_trajectories = await self.collect_batch(batch_size)
            self.trajectories.extend(batch_trajectories)
            
            # 2. Training Phase: Update model
            print(f"🎯 Training on {len(batch_trajectories)} trajectories...")
            training_metrics = self.simulate_training_step(batch_trajectories)
            self.training_history.append(training_metrics)
            
            # 3. Track metrics
            batch_rewards = [t.reward for t in batch_trajectories]
            avg_batch_reward = sum(batch_rewards) / len(batch_rewards)
            self.episode_rewards.extend(batch_rewards)
            
            # 4. Logging
            print(f"✅ Batch completed - Avg Reward: {avg_batch_reward:.3f}")
            print(f"   Policy Loss: {training_metrics['policy_loss']:.3f}")
            print(f"   KL Divergence: {training_metrics['kl_divergence']:.3f}")
            print("-" * 50)
            
            # Simulate checkpoint saving
            if (episode + batch_size) % (self.batch_size * 2) == 0:
                print("💾 Saving checkpoint...")
                self.model.current_checkpoint += 1
        
        # Training summary
        final_metrics = {
            "total_episodes": len(self.trajectories),
            "avg_final_reward": sum(self.episode_rewards[-10:]) / min(10, len(self.episode_rewards)),
            "total_reward": sum(self.episode_rewards),
            "training_steps": len(self.training_history),
            "final_checkpoint": self.model.current_checkpoint
        }
        
        print(f"🎉 Training completed!")
        print(f"   Total episodes: {final_metrics['total_episodes']}")
        print(f"   Average final reward: {final_metrics['avg_final_reward']:.3f}")
        print(f"   Final checkpoint: {final_metrics['final_checkpoint']}")
        
        return final_metrics
    
    def save_results(self, filepath: str):
        """Lưu kết quả training."""
        results = {
            "model_config": self.model_config,
            "episode_rewards": self.episode_rewards,
            "training_history": self.training_history,
            "trajectories": [asdict(t) for t in self.trajectories[-5:]]  # Last 5 for space
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📁 Results saved to {filepath}")


async def main():
    """Main function để chạy basic agent training."""
    
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Model configuration
    model_config = {
        "project": "basic-qa-agent",
        "name": "qwen-qa-v1",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "num_episodes": 20,
        "batch_size": 4,
        "learning_rate": 1e-5
    }
    
    # Tạo trainer
    trainer = BasicAgentTrainer(model_config)
    
    # Chạy training
    try:
        final_metrics = await trainer.train()
        
        # Lưu kết quả
        trainer.save_results("/home/baobao/Projects/Sample-ART/examples/basic_agent/training_results.json")
        
        print("\n" + "="*60)
        print("🎯 TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
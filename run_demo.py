#!/usr/bin/env python3
"""
Demo Script cho Agent Reinforcement Trainer (ART)
=================================================

Script này chạy toàn bộ demo về ART framework, bao gồm:
- Basic Agent training
- Email Agent advanced example  
- Architecture analysis
- GRPO algorithm demonstration

Author: Master AI Engineer
Date: November 2025
"""

import sys
import os
sys.path.append('/home/baobao/Projects/Sample-ART')

import asyncio
import time
from pathlib import Path

# Import examples
from examples.basic_agent.main import BasicAgentTrainer
from examples.email_agent.email_agent import demo_email_agent

def print_header(title: str, char: str = "="):
    """Print formatted header."""
    width = 60
    print()
    print(char * width)
    print(f" {title} ".center(width))
    print(char * width)
    print()

async def run_basic_agent_demo():
    """Run basic agent training demo."""
    print_header("🤖 Basic Agent Training Demo")
    
    # Model configuration
    model_config = {
        "project": "demo-qa-agent",
        "name": "qwen-qa-demo",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "num_episodes": 12,
        "batch_size": 3,
        "learning_rate": 1e-5
    }
    
    # Create trainer
    trainer = BasicAgentTrainer(model_config)
    
    # Run training
    print("🚀 Starting basic agent training...")
    final_metrics = await trainer.train()
    
    # Save results
    results_path = "/home/baobao/Projects/Sample-ART/results/basic_agent_demo.json"
    trainer.save_results(results_path)
    
    print(f"✅ Basic agent training completed!")
    print(f"   Final avg reward: {final_metrics.get('avg_final_reward', 0.0):.3f}")
    print(f"   Total trajectories: {final_metrics.get('total_episodes', 0)}")
    
    return final_metrics

async def run_email_agent_demo():
    """Run email agent demo."""
    print_header("📧 Email Agent Advanced Demo")
    
    print("🔍 Running email search agent demonstration...")
    await demo_email_agent()
    
    print("✅ Email agent demo completed!")

def run_architecture_analysis():
    """Run architecture analysis."""
    print_header("🏗️ Architecture Analysis")
    
    # Import and run core framework analysis
    from core.art_framework.core_framework import (
        ARTConfig, create_inference_engine, create_training_orchestrator
    )
    
    # Create configuration
    config = ARTConfig(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        num_epochs=5,
        batch_size=4
    )
    
    print(f"📊 Configuration Analysis:")
    print(f"   Base Model: {config.base_model}")
    print(f"   Hidden Dim: {config.hidden_dim}")
    print(f"   Num Layers: {config.num_layers}")
    print(f"   LoRA Enabled: {config.use_lora}")
    print(f"   LoRA Rank: {config.lora_rank}")
    
    # Create inference engine
    inference_engine = create_inference_engine(config)
    
    print(f"✅ Architecture analysis completed!")
    print(f"   Inference engine: {type(inference_engine).__name__}")
    print(f"   Current checkpoint: {inference_engine.current_checkpoint}")

def run_performance_analysis():
    """Run performance metrics analysis."""
    print_header("📈 Performance Analysis")
    
    # Simulate performance metrics
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Generate synthetic training data
    episodes = np.arange(1, 51)
    rewards = np.cumsum(np.random.normal(0.1, 0.3, 50)) + np.random.normal(0, 0.1, 50)
    policy_loss = np.exp(-episodes * 0.05) + np.random.normal(0, 0.02, 50)
    value_loss = np.exp(-episodes * 0.03) + np.random.normal(0, 0.01, 50)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('ART Training Performance Analysis', fontsize=16)
    
    # Reward progression
    axes[0, 0].plot(episodes, rewards, 'b-', linewidth=2)
    axes[0, 0].set_title('Reward Progression')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Cumulative Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Policy loss
    axes[0, 1].plot(episodes, policy_loss, 'r-', linewidth=2)
    axes[0, 1].set_title('Policy Loss')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Value loss
    axes[1, 0].plot(episodes, value_loss, 'g-', linewidth=2)
    axes[1, 0].set_title('Value Loss')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning efficiency
    efficiency = rewards / np.maximum(episodes, 1)
    axes[1, 1].plot(episodes, efficiency, 'm-', linewidth=2)
    axes[1, 1].set_title('Learning Efficiency')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Reward per Episode')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = "/home/baobao/Projects/Sample-ART/results/performance_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    
    print(f"📊 Performance metrics generated:")
    print(f"   Final reward: {rewards[-1]:.3f}")
    print(f"   Final policy loss: {policy_loss[-1]:.4f}")
    print(f"   Final value loss: {value_loss[-1]:.4f}")
    print(f"   Learning efficiency: {efficiency[-1]:.4f}")
    print(f"   Plot saved to: {plot_path}")

def print_technical_insights():
    """Print key technical insights về ART."""
    print_header("🧠 Technical Insights & Analysis", "=")
    
    insights = [
        "🎯 **Core Innovation**: GRPO algorithm extends PPO cho multi-step reasoning tasks",
        "🏗️ **Architecture**: Modular design với client-server separation",
        "🔄 **Training Loop**: 4-phase process (Inference → Reward → Training → Checkpoint)",
        "💡 **Reward Engineering**: Multi-dimensional rewards với automatic normalization",
        "⚡ **Optimization**: vLLM integration + LoRA adapters cho efficiency",
        "🛡️ **Safety**: Built-in safety constraints và constitutional AI principles",
        "📊 **Scalability**: Serverless training với W&B integration",
        "🎮 **Applications**: Game agents, email search, tool usage, reasoning tasks"
    ]
    
    for insight in insights:
        print(f"   {insight}")
    
    print("\n🔬 **Key Learning Mechanisms**:")
    mechanisms = [
        "• **Multi-Step Credit Assignment**: GAE với temporal weighting",
        "• **Tool Usage Learning**: Reward shaping cho efficient tool calls",
        "• **Safety Learning**: Constitutional AI principles integration",
        "• **Curriculum Learning**: Progressive difficulty scaling",
        "• **Meta-Learning**: Transfer learning across similar tasks"
    ]
    
    for mechanism in mechanisms:
        print(f"   {mechanism}")
    
    print("\n🚀 **Production Considerations**:")
    considerations = [
        "• **Monitoring**: Comprehensive metrics tracking và alerting",
        "• **Robustness**: Fault tolerance và graceful degradation",
        "• **Scalability**: Horizontal scaling với load balancing",
        "• **Cost Optimization**: LoRA adapters + spot instances",
        "• **Evaluation**: Multi-dimensional evaluation framework"
    ]
    
    for consideration in considerations:
        print(f"   {consideration}")

async def main():
    """Main demo execution."""
    
    print_header("🎉 Agent Reinforcement Trainer (ART) Demo", "=")
    print("Comprehensive demonstration của ART framework")
    print("Repo: https://github.com/OpenPipe/ART")
    print("Analysis by: Master AI Engineer")
    
    start_time = time.time()
    
    try:
        # 1. Basic Agent Demo
        basic_metrics = await run_basic_agent_demo()
        
        # 2. Email Agent Demo  
        await run_email_agent_demo()
        
        # 3. Architecture Analysis
        run_architecture_analysis()
        
        # 4. Performance Analysis
        run_performance_analysis()
        
        # 5. Technical Insights
        print_technical_insights()
        
        # Summary
        total_time = time.time() - start_time
        print_header("✅ Demo Completed Successfully!", "=")
        print(f"   Total execution time: {total_time:.1f} seconds")
        print(f"   Basic agent final reward: {basic_metrics.get('avg_final_reward', 0):.3f}")
        print(f"   Results saved to: /home/baobao/Projects/Sample-ART/results/")
        
        print("\n🎯 **Next Steps**:")
        print("   1. Explore Jupyter notebook: analysis/art_comprehensive_analysis.ipynb")
        print("   2. Review technical documentation: docs/technical_analysis/")
        print("   3. Experiment với different reward functions")
        print("   4. Try advanced examples: email_agent, game_agent")
        print("   5. Implement custom environments cho your use case")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Ensure results directory exists
    os.makedirs("/home/baobao/Projects/Sample-ART/results", exist_ok=True)
    
    # Run demo
    asyncio.run(main())
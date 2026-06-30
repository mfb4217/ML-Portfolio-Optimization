"""
Generate additional visualizations for presentation.
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style for professional plots
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 12

def plot_model_performance_comparison(model_df, save_path):
    """Bar chart comparing average Test AUC by model type."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Group by model and calculate mean Test AUC
    model_perf = model_df.groupby('Model')['Test_AUC'].agg(['mean', 'std']).reset_index()
    model_perf = model_perf.sort_values('mean', ascending=True)
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    bars = ax.barh(model_perf['Model'], model_perf['mean'], 
                   xerr=model_perf['std'], 
                   color=colors[:len(model_perf)], 
                   alpha=0.8, 
                   capsize=5,
                   edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Average Test AUC', fontweight='bold')
    ax.set_ylabel('Model Type', fontweight='bold')
    ax.set_title('Model Performance Comparison (Average Test AUC Across All Stocks)', 
                fontweight='bold', pad=20)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Random (0.5)')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.legend(loc='lower right', frameon=True, fancybox=True, shadow=True)
    
    # Add value labels on bars
    for i, (bar, mean_val) in enumerate(zip(bars, model_perf['mean'])):
        ax.text(mean_val + 0.01, i, f'{mean_val:.3f}', 
               va='center', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved model performance comparison to {save_path}")
    plt.close()

def plot_best_model_distribution(best_models_df, save_path):
    """Pie chart showing distribution of best models across stocks."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    model_counts = best_models_df['Best_Model'].value_counts()
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    explode = [0.05] * len(model_counts)  # Slight separation
    
    # Create custom autopct function
    def make_autopct(values):
        def my_autopct(pct):
            total = sum(values)
            val = int(round(pct*total/100.0))
            return f'{val} stocks\n({pct:.1f}%)'
        return my_autopct
    
    wedges, texts, autotexts = ax.pie(model_counts.values, 
                                     labels=model_counts.index,
                                     autopct=make_autopct(model_counts.values),
                                     colors=colors[:len(model_counts)],
                                     explode=explode,
                                     shadow=True,
                                     startangle=90,
                                     textprops={'fontsize': 12, 'fontweight': 'bold'})
    
    ax.set_title('Best Model Selection Across 10 Stocks', fontweight='bold', pad=20, fontsize=16)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved best model distribution to {save_path}")
    plt.close()

def plot_optimization_metrics_comparison(comparison_df, save_path):
    """Side-by-side bar chart comparing Mean-Variance vs CVaR metrics."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    methods = comparison_df['Method'].values
    metrics = ['Annualized_Return', 'Sharpe_Ratio', 'Volatility', 'Max_Drawdown']
    metric_labels = ['Annualized Return', 'Sharpe Ratio', 'Volatility', 'Max Drawdown']
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # Normalize metrics for comparison (except Max Drawdown which is already negative)
    mv_values = []
    cvar_values = []
    for metric in metrics:
        mv_val = comparison_df[comparison_df['Method'] == 'Mean-Variance'][metric].values[0]
        cvar_val = comparison_df[comparison_df['Method'] == 'CVaR'][metric].values[0]
        
        if metric == 'Max_Drawdown':
            # For drawdown, show absolute value (already negative)
            mv_values.append(abs(mv_val))
            cvar_values.append(abs(cvar_val))
        else:
            mv_values.append(mv_val)
            cvar_values.append(cvar_val)
    
    bars1 = ax.bar(x - width/2, mv_values, width, label='Mean-Variance', 
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, cvar_values, width, label='CVaR', 
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Performance Metric', fontweight='bold')
    ax.set_ylabel('Value', fontweight='bold')
    ax.set_title('Portfolio Optimization: Mean-Variance vs CVaR Comparison', 
                fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved optimization comparison to {save_path}")
    plt.close()

def plot_test_auc_by_stock(best_models_df, save_path):
    """Bar chart showing Test AUC for best model of each stock."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Sort by Test AUC
    sorted_df = best_models_df.sort_values('Test_AUC', ascending=True)
    
    colors = ['#2E86AB' if model == 'SparseLogisticRegression' 
              else '#A23B72' if model == 'XGBoost' 
              else '#F18F01' 
              for model in sorted_df['Best_Model']]
    
    bars = ax.barh(range(len(sorted_df)), sorted_df['Test_AUC'], 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_yticks(range(len(sorted_df)))
    ax.set_yticklabels(sorted_df['Stock'])
    ax.set_xlabel('Test AUC', fontweight='bold')
    ax.set_ylabel('Stock', fontweight='bold')
    ax.set_title('Best Model Test AUC by Stock', fontweight='bold', pad=20)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Random (0.5)')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.legend(loc='lower right', frameon=True, fancybox=True, shadow=True)
    
    # Add value labels
    for i, (bar, auc) in enumerate(zip(bars, sorted_df['Test_AUC'])):
        ax.text(auc + 0.005, i, f'{auc:.3f}', 
               va='center', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved test AUC by stock to {save_path}")
    plt.close()

def plot_sharpe_comparison(comparison_df, save_path):
    """Bar chart comparing Sharpe ratios."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    methods = comparison_df['Method'].values
    sharpe_ratios = comparison_df['Sharpe_Ratio'].values
    
    colors = ['#2E86AB', '#A23B72']
    bars = ax.bar(methods, sharpe_ratios, color=colors, alpha=0.8, 
                 edgecolor='black', linewidth=2, width=0.6)
    
    ax.set_ylabel('Sharpe Ratio', fontweight='bold')
    ax.set_title('Risk-Adjusted Performance: Sharpe Ratio Comparison', 
                fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value labels
    for bar, ratio in zip(bars, sharpe_ratios):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{ratio:.2f}',
               ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Add benchmark line (Sharpe > 1 is good, > 2 is excellent)
    ax.axhline(y=1.0, color='green', linestyle='--', linewidth=1.5, alpha=0.6, label='Good (1.0)')
    ax.axhline(y=2.0, color='orange', linestyle='--', linewidth=1.5, alpha=0.6, label='Excellent (2.0)')
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved Sharpe comparison to {save_path}")
    plt.close()

def main():
    # Set up paths
    project_root = Path(__file__).parent.parent
    results_dir = project_root / "results"
    output_dir = project_root / "results" / "presentation_plots"
    output_dir.mkdir(exist_ok=True)
    
    print("Loading data...")
    model_df = pd.read_csv(results_dir / "model_comparison_all_stocks.csv")
    best_models_df = pd.read_csv(results_dir / "best_models_per_stock.csv")
    comparison_df = pd.read_csv(results_dir / "optimization_comparison_classification.csv")
    
    print(f"✓ Loaded {len(model_df)} model records")
    print(f"✓ Loaded {len(best_models_df)} best model records")
    print(f"✓ Loaded optimization comparison data")
    
    # Generate plots
    print("\nGenerating additional plots...")
    
    # 1. Model performance comparison
    plot_model_performance_comparison(
        model_df,
        output_dir / "model_performance_comparison.png"
    )
    
    # 2. Best model distribution
    plot_best_model_distribution(
        best_models_df,
        output_dir / "best_model_distribution.png"
    )
    
    # 3. Optimization metrics comparison
    plot_optimization_metrics_comparison(
        comparison_df,
        output_dir / "optimization_metrics_comparison.png"
    )
    
    # 4. Test AUC by stock
    plot_test_auc_by_stock(
        best_models_df,
        output_dir / "test_auc_by_stock.png"
    )
    
    # 5. Sharpe ratio comparison
    plot_sharpe_comparison(
        comparison_df,
        output_dir / "sharpe_comparison.png"
    )
    
    print(f"\n✓ All additional plots saved to {output_dir}")

if __name__ == "__main__":
    main()


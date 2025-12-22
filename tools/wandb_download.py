import pandas as pd
import wandb
from typing import Dict, Any
from datetime import datetime


def flatten_dict(d: Dict[str, Any], prefix: str = '') -> Dict[str, Any]:
    """
    Flatten a nested dictionary into a single level dictionary.
    Keys are joined with underscores to maintain hierarchy information.
    """
    items: list = []
    for k, v in d.items():
        new_key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key).items())
        else:
            items.append((new_key, v))
    return dict(items)

def get_runs_data(entity_project: str) -> pd.DataFrame:
    """
    Get runs data from W&B and return a flattened DataFrame.
    
    Args:
        entity_project: String in format "entity/project-name"
        
    Returns:
        DataFrame with flattened metrics and config data
    """
    api = wandb.Api()
    runs = api.runs(entity_project)
    
    runs_data = []
    for run in runs:
        # Start with basic run info
        run_data = {
            "run_id": run.id,
            "run_name": run.name,
            "run_state": run.state,
            "created_at": run.created_at,
            "heartbeat_at": run.heartbeat_at
        }
        
        # Add flattened summary metrics
        summary_dict = run.summary._json_dict
        flattened_summary = flatten_dict(summary_dict, 'metric')
        run_data.update(flattened_summary)
        
        # Add flattened config
        config_dict = {k: v for k, v in run.config.items() 
                      if not k.startswith('_')}
        flattened_config = flatten_dict(config_dict, 'config')
        run_data.update(flattened_config)
        
        runs_data.append(run_data)
    
    # Create DataFrame
    df = pd.DataFrame(runs_data)
    
    # Clean up column names
    df.columns = [col.replace('.', '_') for col in df.columns]
    
    return df

if __name__ == "__main__":
    # Example usage
    entity_project = "agr21/advanced-sam-3"  # Your entity/project
    
    # Get flattened DataFrame
    df = get_runs_data(entity_project)
    
    # Save to CSV
    current_date = datetime.now().strftime('%d-%m-%Y')
    output_file = f"results/{current_date}.csv"
    df.to_csv(output_file, index=False)
    
    # Print summary
    print(f"\nSaved {len(df)} runs to {output_file}")

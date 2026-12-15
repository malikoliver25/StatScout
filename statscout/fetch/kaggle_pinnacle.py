"""
Kaggle Pinnacle Player Props Downloader & Grader.

Downloads: minmaxer/pinnacle-player-props-results-nba-nhl
Grades against paper ledger in calibrate.py

NOTE: Requires kaggle.json in ~/.kaggle/ or KAGGLE_USERNAME/KAGGLE_KEY env vars.
"""
import os
import json
import subprocess
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any

KAGGLE_DATASET = "minmaxer/pinnacle-player-props-results-nba-nhl"
DATA_DIR = Path("statscout/data/kaggle")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def download_dataset() -> Path:
    """Download Kaggle dataset if not present."""
    ensure_dirs()
    
    # Check if already downloaded
    csv_files = list(RAW_DIR.glob("*.csv"))
    if csv_files:
        print(f"Found {len(csv_files)} existing CSV files in {RAW_DIR}")
        return RAW_DIR
    
    print(f"Downloading {KAGGLE_DATASET} from Kaggle...")
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(RAW_DIR), "--unzip"],
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode != 0:
            raise RuntimeError(f"Kaggle download failed: {result.stderr}")
        print("Download complete")
    except FileNotFoundError:
        raise RuntimeError("kaggle CLI not installed. Run: pip install kaggle && kaggle config set -n path -v /path/to/kaggle.json")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Kaggle download timed out")
    
    return RAW_DIR

def load_props_data() -> pd.DataFrame:
    """Load and combine all CSV files."""
    download_dataset()
    
    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")
    
    print(f"Loading {len(csv_files)} CSV files...")
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
            print(f"  {f.name}: {len(df)} rows, {len(df.columns)} cols")
        except Exception as e:
            print(f"  Failed to load {f.name}: {e}")
    
    if not dfs:
        raise ValueError("No valid CSV files loaded")
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined: {len(combined)} rows")
    return combined

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names across different Kaggle datasets."""
    col_map = {
        'player_name': 'player',
        'player': 'player',
        'player_id': 'player_id',
        'market': 'market',
        'market_type': 'market',
        'stat_type': 'market',
        'line': 'line',
        'spread': 'line',
        'total': 'line',
        'over_odds': 'over_odds',
        'over_price': 'over_odds',
        'over': 'over_odds',
        'under_odds': 'under_odds',
        'under_price': 'under_odds',
        'under': 'under_odds',
        'book': 'book',
        'sportsbook': 'book',
        'bookmaker': 'book',
        'game_id': 'game_id',
        'game_date': 'game_date',
        'date': 'game_date',
        'result': 'result',
        'outcome': 'result',
        'won': 'result',
        'result_value': 'result_value',
        'player_result': 'result_value',
        'league': 'league',
        'sport': 'league',
    }
    
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    
    required = ['player', 'market', 'line', 'over_odds', 'under_odds', 'book', 'result']
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Warning: Missing columns: {missing}")
        print(f"Available columns: {list(df.columns)}")
    
    return df

def filter_pinnacle(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Pinnacle lines only."""
    if 'book' not in df.columns:
        return df
    
    pinnacle_mask = df['book'].str.lower().str.contains('pinnacle', na=False)
    pinnacle = df[pinnacle_mask].copy()
    print(f"Pinnacle lines: {len(pinnacle)} / {len(df)}")
    return pinnacle

def grade_props(df: pd.DataFrame) -> pd.DataFrame:
    """Grade props: compute CLV, outcome, etc."""
    df = df.copy()
    
    if 'result' in df.columns:
        if df['result'].dtype == 'object':
            df['won'] = df['result'].str.lower().isin(['won', 'win', 'true', '1', 'yes'])
        else:
            df['won'] = df['result'].astype(bool)
    
    if 'over_odds' in df.columns and 'under_odds' in df.columns:
        df['over_implied'] = df['over_odds'].apply(lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5)
        df['under_implied'] = df['under_odds'].apply(lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5)
        
        total_implied = df['over_implied'] + df['under_implied']
        df['over_fair'] = df['over_implied'] / total_implied
        df['under_fair'] = df['under_implied'] / total_implied
    
    return df

def compute_clv_metrics(df: pd.DataFrame, our_lines: Dict = None) -> Dict:
    """Compute CLV metrics for our signals vs Pinnacle close."""
    if df.empty:
        return {}
    
    metrics = {}
    
    if 'won' in df.columns:
        metrics['win_rate'] = df['won'].mean()
        metrics['total_props'] = len(df)
        metrics['won'] = int(df['won'].sum())
        metrics['lost'] = int((~df['won']).sum())
    
    if 'market' in df.columns:
        market_stats = df.groupby('market').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean')
        ).to_dict()
        metrics['by_market'] = market_stats
    
    if 'book' in df.columns:
        book_stats = df.groupby('book').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean')
        ).to_dict()
        metrics['by_book'] = book_stats
    
    return metrics

def compare_with_paper_ledger(df: pd.DataFrame, ledger_path: str = "statscout/engine/calibrate.py") -> Dict:
    """Compare Pinnacle data with our paper ledger."""
    ledger_data = []
    if os.path.exists(ledger_path):
        with open(ledger_path, 'r') as f:
            content = f.read()
        import re
        ledger_match = re.search(r'PAPER_LEDGER\s*=\s*(\[.*?\])', content, re.DOTALL)
        if ledger_match:
            try:
                ledger_data = eval(ledger_match.group(1))
                print(f"Loaded {len(ledger_data)} paper ledger entries")
            except:
                pass
    
    if not ledger_data:
        return {"error": "No paper ledger found"}
    
    results = {
        "ledger_entries": len(ledger_data),
        "pinnacle_props": len(df),
        "comparison": "Available for manual review"
    }
    
    return results

def save_processed(df: pd.DataFrame, name: str = "pinnacle_props_processed") -> Path:
    """Save processed DataFrame."""
    ensure_dirs()
    out_path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved to {out_path}")
    return out_path

def main():
    """Main entry point."""
    print("=" * 60)
    print("KAGGLE PINNACLE PLAYER PROPS DOWNLOADER & GRADER")
    print("=" * 60)
    
    df = load_props_data()
    df = standardize_columns(df)
    pinnacle = filter_pinnacle(df)
    pinnacle = grade_props(pinnacle)
    metrics = compute_clv_metrics(pinnacle)
    
    print("\nMetrics:")
    for k, v in metrics.items():
        if k not in ['by_market', 'by_book']:
            print(f"  {k}: {v}")
    
    if 'by_market' in metrics:
        print("\nBy Market:")
        for market, stats in metrics['by_market']['count'].items():
            wr = metrics['by_market']['win_rate'].get(market, 0)
            print(f"  {market}: {stats} props, {wr:.1%} win rate")
    
    comparison = compare_with_paper_ledger(pinnacle)
    print(f"\nPaper Ledger Comparison: {comparison}")
    
    save_processed(pinnacle)
    
    print("\nDone! Processed data saved to statscout/data/kaggle/processed/")
    return pinnacle, metrics

if __name__ == "__main__":
    main()

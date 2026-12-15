"""
Kaggle Pinnacle CLV Grader (READ-ONLY).
Downloads Kaggle Pinnacle Player Props CSV, grades prop_picks table against Pinnacle closes.
Outputs CLV metrics - NO DATABASE WRITES.
Auto-extends date range by checking for multiple dataset files.
"""
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd

KAGGLE_DATASET = "minmaxer/pinnacle-player-props-results-nba-nhl"
DATA_DIR = Path("statscout/data/kaggle")
RAW_DIR = Path("statscout/data/kaggle/raw")
PROCESSED_DIR = Path("statscout/data/kaggle/processed")

def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    Path("statscout/data/kaggle/processed").mkdir(parents=True, exist_ok=True)

def download_kaggle_dataset() -> bool:
    """Download Kaggle dataset if not present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    Path("statscout/data/kaggle/processed").mkdir(parents=True, exist_ok=True)
    
    csv_files = list(RAW_DIR.glob("*.csv"))
    if csv_files:
        print(f"Found {len(csv_files)} existing CSV files in {RAW_DIR}")
        return True
    
    print(f"Downloading {KAGGLE_DATASET} from Kaggle...")
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", "statscout/data/kaggle/raw", "--unzip"],
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode != 0:
            print(f"Kaggle download failed: {result.stderr}")
            return False
        print("Download complete")
        return True
    except FileNotFoundError:
        print("kaggle CLI not installed. Run: pip install kaggle && kaggle config set -n path -v /path/to/kaggle.json")
        return False
    except subprocess.TimeoutExpired:
        print("Kaggle download timed out")
        return False

def load_pinnacle_data() -> "pd.DataFrame":
    """Load and standardize Pinnacle props data from all available CSV files."""
    import pandas as pd
    
    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {RAW_DIR}")
        return pd.DataFrame()
    
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
            print(f"  Loaded {f.name}: {len(df)} rows")
        except Exception as e:
            print(f"  Failed to load {f.name}: {e}")
    
    if not dfs:
        return pd.DataFrame()
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined Pinnacle data: {len(combined)} rows from {len(csv_files)} files")
    return combined

def standardize_pinnacle_columns(df: "pd.DataFrame") -> "pd.DataFrame":
    """Standardize Kaggle Pinnacle column names to our schema."""
    col_map = {
        'stat': 'market',
        'close_line': 'line',
        'close_over': 'close_over',
        'close_under': 'close_under',
        'close_fair_over': 'close_fair_over',
        'actual': 'result_value',
        'result': 'result',
        'league': 'league',
        'player': 'player',
    }
    
    df = df.rename(columns={k: v for k, v in col_map.items() if k in col_map})
    # Add 'sport' from 'league'
    if 'league' in df.columns and 'sport' not in df.columns:
        df['sport'] = df['league']
    
    print(f"Filtered to Pinnacle: {len(df)} rows")
    return df

def grade_pinnacle_props(df: "pd.DataFrame") -> "pd.DataFrame":
    """Grade Pinnacle props: compute win/loss."""
    df = df.copy()
    
    if 'result' in df.columns:
        if df['result'].dtype == 'object':
            df['won'] = df['result'].str.lower().isin(['won', 'win', 'true', '1', 'yes', 'over'])
        else:
            df['won'] = df['result'].astype(bool)
    
    if 'close_over' in df.columns and 'close_under' in df.columns:
        df['over_implied'] = df['close_over'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        df['under_implied'] = df['close_under'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        total_implied = df['over_implied'] + df['under_implied']
        df['over_fair'] = df['over_implied'] / total_implied
        df['under_fair'] = df['under_implied'] / total_implied
    
    return df

def fetch_prop_picks(db) -> "pd.DataFrame":
    """Fetch prop_picks from database (paper=0, not CLV excluded)."""
    query = """
        SELECT id, event_id, sport, side, market, point, price,
               model_prob, implied_prob, edge, pinnacle_close_price,
               pinnacle_close_ts, clv_delta, result
        FROM prop_picks
        WHERE paper = 0 AND clv_excluded = 0
    """
    rows = db.execute(query).fetchall()
    if not rows:
        import pandas as pd
        return pd.DataFrame()
    
    import pandas as pd
    df = pd.DataFrame(rows, columns=[
        'id', 'event_id', 'sport', 'side', 'market', 'point', 'price',
        'model_prob', 'implied_prob', 'edge', 'pinnacle_close_price',
        'pinnacle_close_ts', 'clv_delta', 'result'
    ])
    # Derive 'won' from result
    if not df.empty and 'result' in df.columns:
        if df['result'].dtype == 'object':
            df['won'] = df['result'].str.lower().isin(['won', 'win', 'true', '1', 'yes'])
        else:
            df['won'] = df['result'].astype(bool)
    return df

def join_props_with_pinnacle(prop_picks: "pd.DataFrame", pinnacle: "pd.DataFrame") -> "pd.DataFrame":
    """
    Join prop_picks with Pinnacle data on sport + market + point.
    Pinnacle has 'line' column, prop_picks has 'point' column - they are the same concept.
    """
    import pandas as pd
    
    if prop_picks.empty or pinnacle.empty:
        return pd.DataFrame()
    
    prop_picks = prop_picks.copy()
    pinnacle = pinnacle.copy()
    
    market_map = {
        'points': 'points',
        'rebounds': 'rebounds',
        'assists': 'assists',
        'pts': 'points',
        'reb': 'rebounds',
        'ast': 'assists',
        'pts+reb+ast': 'pra',
        'pra': 'pra',
        '3pm': 'threes',
        'threes': 'threes',
        'Goals': 'goals',
        'Points': 'points',
        'Assists': 'assists',
        'Rebounds': 'rebounds',
        # Our prop market names
        'player_rebounds': 'rebounds',
        'player_assists': 'assists',
        'player_points': 'points',
        'player_points_rebounds_assists': 'pra',
        'player_points_rebounds': 'pts_rebs',
    }
    
    # Create market_norm on both sides
    prop_picks['market_norm'] = prop_picks['market'].str.lower().map({
        'player_rebounds': 'rebounds',
        'player_assists': 'assists',
        'player_points': 'points',
        'player_points_rebounds_assists': 'pra',
        'player_points_rebounds': 'pts_rebs',
    }).fillna(prop_picks['market'].str.lower())
    
    # Pinnacle column is 'market' after standardization
    pinnacle['market_norm'] = pinnacle['market'].str.lower().map({
        'Points': 'points',
        'Rebounds': 'rebounds',
        'Assists': 'assists',
        'Goals': 'goals',
        'Shots On Goal': 'shots_on_goal',
        'Pts & Rebs & Asts': 'pra',
        'Threes Made': 'threes',
        'Saves': 'saves',
    }).fillna(pinnacle['market'].str.lower())
    
    merged = pd.merge(
        prop_picks,
        pinnacle,
        left_on=['sport', 'market_norm', 'point'],
        right_on=['sport', 'market_norm', 'line'],
        how='left',
        suffixes=('', '_pinnacle')
    )
    
    return merged

def compute_clv_metrics(merged: "pd.DataFrame") -> Dict:
    """Compute CLV metrics from joined data."""
    import pandas as pd
    
    if merged.empty:
        return {"error": "No matched props"}
    
    # Check how many rows have actual Pinnacle data (non-null close_over)
    matched = merged[merged['close_over'].notna()]
    
    if matched.empty:
        return {
            "warning": "Zero actual Pinnacle matches - no CLV computable. Kaggle dataset window may not overlap with prop_picks date range. Consider using live APIs (PuckAPI, EndzoneAPI, DunkAPI) via prop_history.py for real-time CLV.",
            "total_our_props": len(merged),
            "matched_count": 0,
            "metrics": {}
        }
    
    metrics = {}
    
    if 'price' in matched.columns and 'close_over' in matched.columns:
        our_implied = matched['price'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        pinnacle_fair = matched.get('close_fair_over', pd.Series([0.5] * len(matched)))
        clv = (matched['price'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        ) - matched.get('close_fair_over', pd.Series([0.5] * len(matched)))) * 100
        metrics['avg_clv_pct'] = float(clv.mean())
        metrics['median_clv_pct'] = float(clv.median())
        metrics['clv_std'] = float(clv.std())
        metrics['props_with_positive_clv'] = int((clv > 0).sum())
        metrics['props_with_negative_clv'] = int((clv < 0).sum())
    
    if 'won' in matched.columns:
        metrics['total_props'] = len(matched)
        metrics['won'] = int(matched['won'].sum())
        metrics['lost'] = int((~matched['won']).sum())
        metrics['win_rate'] = float(matched['won'].mean())
    
    if 'sport' in matched.columns and 'won' in matched.columns:
        sport_stats = matched.groupby('sport').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean'),
            avg_clv=('price', lambda x: float(x.mean()) if len(x) > 0 else 0)
        ).to_dict()
        metrics['by_sport'] = sport_stats
    
    if 'market_norm' in matched.columns and 'won' in matched.columns:
        market_stats = matched.groupby('market_norm').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean')
        ).to_dict()
        metrics['by_market'] = market_stats
    
    return {
        "matched_count": len(matched),
        "metrics": metrics
    }

def run_kaggle_clv_grading(db) -> Dict:
    """Main entry point: run full Kaggle Pinnacle CLV grading (READ-ONLY)."""
    import pandas as pd
    from pathlib import Path
    
    print("=" * 60)
    print("KAGGLE PINNACLE CLV GRADING (READ-ONLY)")
    print("=" * 60)
    
    print("\n1. Loading Pinnacle data from Kaggle...")
    pinnacle = load_pinnacle_data()
    if pinnacle.empty:
        return {"error": "No Pinnacle data loaded"}
    
    pinnacle = standardize_pinnacle_columns(pinnacle)
    pinnacle = grade_pinnacle_props(pinnacle)
    print(f"   Pinnacle props: {len(pinnacle)}")
    
    print("\n2. Fetching prop_picks from database...")
    prop_picks = fetch_prop_picks(db)
    print(f"   Our prop picks: {len(prop_picks)}")
    
    if prop_picks.empty:
        return {"error": "No prop picks to grade"}
    
    print("\n3. Joining with Pinnacle data...")
    merged = join_props_with_pinnacle(prop_picks, pinnacle)
    matched_count = len(merged[merged['close_over'].notna()])
    print(f"   Total merged: {len(merged)} | Matched with Pinnacle: {matched_count}")
    
    if merged.empty:
        return {"error": "No matches between prop_picks and Pinnacle data"}
    
    print("\n4. Computing CLV metrics...")
    metrics = compute_clv_metrics(merged)
    
    print("\n" + "=" * 60)
    print("CLV GRADING COMPLETE (READ-ONLY)")
    print("=" * 60)
    
    return {
        "pinnacle_props": len(pinnacle),
        "our_props": len(prop_picks),
        "total_merged": len(merged),
        "matched_count": len(merged[merged['close_over'].notna()]),
        "metrics": metrics
    }

def load_pinnacle_data() -> "pd.DataFrame":
    """Load and standardize Pinnacle props data from all available CSV files."""
    import pandas as pd
    
    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {RAW_DIR}")
        return pd.DataFrame()
    
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
            print(f"  Loaded {f.name}: {len(df)} rows")
        except Exception as e:
            print(f"  Failed to load {f.name}: {e}")
    
    if not dfs:
        return pd.DataFrame()
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined Pinnacle data: {len(combined)} rows from {len(csv_files)} files")
    return combined

def standardize_pinnacle_columns(df: "pd.DataFrame") -> "pd.DataFrame":
    """Standardize Kaggle Pinnacle column names to our schema."""
    col_map = {
        'stat': 'market',
        'close_line': 'line',
        'close_over': 'close_over',
        'close_under': 'close_under',
        'close_fair_over': 'close_fair_over',
        'actual': 'result_value',
        'result': 'result',
        'league': 'league',
        'player': 'player',
    }
    
    df = df.rename(columns={k: v for k, v in col_map.items() if k in col_map})
    # Add 'sport' from 'league'
    if 'league' in df.columns and 'sport' not in df.columns:
        df['sport'] = df['league']
    
    print(f"Filtered to Pinnacle: {len(df)} rows")
    return df

def grade_pinnacle_props(df: "pd.DataFrame") -> "pd.DataFrame":
    """Grade Pinnacle props: compute win/loss."""
    df = df.copy()
    
    if 'result' in df.columns:
        if df['result'].dtype == 'object':
            df['won'] = df['result'].str.lower().isin(['won', 'win', 'true', '1', 'yes', 'over'])
        else:
            df['won'] = df['result'].astype(bool)
    
    if 'close_over' in df.columns and 'close_under' in df.columns:
        df['over_implied'] = df['close_over'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        df['under_implied'] = df['close_under'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        total_implied = df['over_implied'] + df['under_implied']
        df['over_fair'] = df['over_implied'] / total_implied
        df['under_fair'] = df['under_implied'] / total_implied
    
    return df

def fetch_prop_picks(db) -> "pd.DataFrame":
    """Fetch prop_picks from database (paper=0, not CLV excluded)."""
    query = """
        SELECT id, event_id, sport, side, market, point, price,
               model_prob, implied_prob, edge, pinnacle_close_price,
               pinnacle_close_ts, clv_delta, result
        FROM prop_picks
        WHERE paper = 0 AND clv_excluded = 0
    """
    rows = db.execute(query).fetchall()
    if not rows:
        import pandas as pd
        return pd.DataFrame()
    
    import pandas as pd
    df = pd.DataFrame(rows, columns=[
        'id', 'event_id', 'sport', 'side', 'market', 'point', 'price',
        'model_prob', 'implied_prob', 'edge', 'pinnacle_close_price',
        'pinnacle_close_ts', 'clv_delta', 'result'
    ])
    # Derive 'won' from result
    if not df.empty and 'result' in df.columns:
        if df['result'].dtype == 'object':
            df['won'] = df['result'].str.lower().isin(['won', 'win', 'true', '1', 'yes'])
        else:
            df['won'] = df['result'].astype(bool)
    return df

def join_props_with_pinnacle(prop_picks: "pd.DataFrame", pinnacle: "pd.DataFrame") -> "pd.DataFrame":
    """
    Join prop_picks with Pinnacle data on sport + market + point.
    Pinnacle has 'line' column, prop_picks has 'point' column - they are the same concept.
    """
    import pandas as pd
    
    if prop_picks.empty or pinnacle.empty:
        return pd.DataFrame()
    
    prop_picks = prop_picks.copy()
    pinnacle = pinnacle.copy()
    
    market_map = {
        'points': 'points',
        'rebounds': 'rebounds',
        'assists': 'assists',
        'pts': 'points',
        'reb': 'rebounds',
        'ast': 'assists',
        'pts+reb+ast': 'pra',
        'pra': 'pra',
        '3pm': 'threes',
        'threes': 'threes',
        'Goals': 'goals',
        'Points': 'points',
        'Assists': 'assists',
        'Rebounds': 'rebounds',
        # Our prop market names
        'player_rebounds': 'rebounds',
        'player_assists': 'assists',
        'player_points': 'points',
        'player_points_rebounds_assists': 'pra',
        'player_points_rebounds': 'pts_rebs',
    }
    
    # Create market_norm on both sides
    prop_picks['market_norm'] = prop_picks['market'].str.lower().map({
        'player_rebounds': 'rebounds',
        'player_assists': 'assists',
        'player_points': 'points',
        'player_points_rebounds_assists': 'pra',
        'player_points_rebounds': 'pts_rebs',
    }).fillna(prop_picks['market'].str.lower())
    
    # Pinnacle column is 'market' after standardization
    pinnacle['market_norm'] = pinnacle['market'].str.lower().map({
        'Points': 'points',
        'Rebounds': 'rebounds',
        'Assists': 'assists',
        'Goals': 'goals',
        'Shots On Goal': 'shots_on_goal',
        'Pts & Rebs & Asts': 'pra',
        'Threes Made': 'threes',
        'Saves': 'saves',
    }).fillna(pinnacle['market'].str.lower())
    
    merged = pd.merge(
        prop_picks,
        pinnacle,
        left_on=['sport', 'market_norm', 'point'],
        right_on=['sport', 'market_norm', 'line'],
        how='left',
        suffixes=('', '_pinnacle')
    )
    
    return merged

def compute_clv_metrics(merged: "pd.DataFrame") -> Dict:
    """Compute CLV metrics from joined data."""
    import pandas as pd
    
    if merged.empty:
        return {"error": "No matched props"}
    
    # Check how many rows have actual Pinnacle data (non-null close_over)
    matched = merged[merged['close_over'].notna()]
    
    if matched.empty:
        return {
            "warning": "Zero actual Pinnacle matches - no CLV computable. Kaggle dataset window may not overlap with prop_picks date range. Consider using live APIs (PuckAPI, EndzoneAPI, DunkAPI) via prop_history.py for real-time CLV.",
            "total_our_props": len(merged),
            "matched_count": 0,
            "metrics": {}
        }
    
    metrics = {}
    
    if 'price' in matched.columns and 'close_over' in matched.columns:
        our_implied = matched['price'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        )
        pinnacle_fair = matched.get('close_fair_over', pd.Series([0.5] * len(matched)))
        clv = (matched['price'].apply(
            lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100) if x < 0 else 0.5
        ) - matched.get('close_fair_over', pd.Series([0.5] * len(matched)))) * 100
        metrics['avg_clv_pct'] = float(clv.mean())
        metrics['median_clv_pct'] = float(clv.median())
        metrics['clv_std'] = float(clv.std())
        metrics['props_with_positive_clv'] = int((clv > 0).sum())
        metrics['props_with_negative_clv'] = int((clv < 0).sum())
    
    if 'won' in matched.columns:
        metrics['total_props'] = len(matched)
        metrics['won'] = int(matched['won'].sum())
        metrics['lost'] = int((~matched['won']).sum())
        metrics['win_rate'] = float(matched['won'].mean())
    
    if 'sport' in matched.columns and 'won' in matched.columns:
        sport_stats = matched.groupby('sport').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean'),
            avg_clv=('price', lambda x: float(x.mean()) if len(x) > 0 else 0)
        ).to_dict()
        metrics['by_sport'] = sport_stats
    
    if 'market_norm' in matched.columns and 'won' in matched.columns:
        market_stats = matched.groupby('market_norm').agg(
            count=('won', 'count'),
            win_rate=('won', 'mean')
        ).to_dict()
        metrics['by_market'] = market_stats
    
    return {
        "matched_count": len(matched),
        "metrics": metrics
    }

def run_kaggle_clv_grading(db) -> Dict:
    """Main entry point: run full Kaggle Pinnacle CLV grading (READ-ONLY)."""
    import pandas as pd
    from pathlib import Path
    
    print("=" * 60)
    print("KAGGLE PINNACLE CLV GRADING (READ-ONLY)")
    print("=" * 60)
    
    print("\n1. Loading Pinnacle data from Kaggle...")
    pinnacle = load_pinnacle_data()
    if pinnacle.empty:
        return {"error": "No Pinnacle data loaded"}
    
    pinnacle = standardize_pinnacle_columns(pinnacle)
    pinnacle = grade_pinnacle_props(pinnacle)
    print(f"   Pinnacle props: {len(pinnacle)}")
    
    print("\n2. Fetching prop_picks from database...")
    prop_picks = fetch_prop_picks(db)
    print(f"   Our prop picks: {len(prop_picks)}")
    
    if prop_picks.empty:
        return {"error": "No prop picks to grade"}
    
    print("\n3. Joining with Pinnacle data...")
    merged = join_props_with_pinnacle(prop_picks, pinnacle)
    matched_count = len(merged[merged['close_over'].notna()])
    print(f"   Total merged: {len(merged)} | Matched with Pinnacle: {matched_count}")
    
    if merged.empty:
        return {"error": "No matches between prop_picks and Pinnacle data"}
    
    print("\n4. Computing CLV metrics...")
    metrics = compute_clv_metrics(merged)
    
    print("\n" + "=" * 60)
    print("CLV GRADING COMPLETE (READ-ONLY)")
    print("=" * 60)
    
    return {
        "pinnacle_props": len(pinnacle),
        "our_props": len(prop_picks),
        "total_merged": len(merged),
        "matched_count": len(merged[merged['close_over'].notna()]),
        "metrics": metrics
    }

# Module-level imports
from pathlib import Path
import pandas as pd
import json

if __name__ == "__main__":
    from statscout import db as dbmod
    db = dbmod.connect()
    result = run_kaggle_clv_grading(db)
    print(json.dumps(result, indent=2))

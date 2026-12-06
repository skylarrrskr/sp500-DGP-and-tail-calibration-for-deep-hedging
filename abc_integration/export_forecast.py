"""Optional local export of an already saved forecast; not a simulation runner."""
import argparse,json
from pathlib import Path
import numpy as np
from .forecast_loader import load_saved_forecast,reconstruct_prices

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--sha256',required=True,help='Expected hash from the approved frozen path manifest')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--initial-price',type=float,help='Explicit initial spot; no default is inferred')
    a=p.parse_args(); f=load_saved_forecast(a.input,expected_sha256=a.sha256)
    record={'model':f.model,'seed':f.seed,'origin_date':f.origin_date,'information_cutoff_date':f.origin_date,'target_start_date':f.target_start_date,'target_end_date':f.target_end_date,'horizon':f.horizon,'units':'decimal log return','input_sha256':f.artifact_sha256,'conditional_mean_day1':f.conditional_mean,'conditional_std_day1':f.conditional_std,'nu':f.nu,'conditional_volatility_paths':'NOT PROVIDED'}
    data={'daily_log_returns':f.daily_log_returns,'cumulative_log_returns':f.cumulative_log_returns,'metadata':np.array(json.dumps(record))}
    if f.stored_prices is not None: data['original_normalized_prices']=f.stored_prices
    if a.initial_price is not None:
        record['initial_price']=a.initial_price
        data['prices_reconstructed']=reconstruct_prices(f.daily_log_returns,a.initial_price)
        data['metadata']=np.array(json.dumps(record))
    if a.out.exists():raise FileExistsError(a.out)
    with a.out.open('xb') as out:np.savez_compressed(out,**data)

if __name__=='__main__':main()

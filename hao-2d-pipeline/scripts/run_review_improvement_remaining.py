"""Finish validation-only experiments, freeze/refit, and evaluate without test-driven choices."""
import argparse,json
import torch
import followup_review_study as study
import finalize_review_improvement as final

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=130);args=ap.parse_args();torch.set_num_threads(4)
    final.m.study(argparse.Namespace(device='cuda',epochs=args.epochs,only=None))
    study.replicate(argparse.Namespace(device='cuda',epochs=args.epochs))
    if not (final.m.STUDY/'deployment_model.json').exists():final.refit(torch.device('cuda'))
    if not (final.m.STUDY/'comparison.json').exists():final.evaluate(torch.device('cuda'))
    if not (final.m.STUDY/'all_predictions/run.json').exists():final.predict_all(torch.device('cuda'))
    print('IMPROVEMENT PIPELINE COMPLETE',flush=True)

if __name__=='__main__':main()

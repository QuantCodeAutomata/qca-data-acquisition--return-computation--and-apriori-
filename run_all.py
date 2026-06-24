"""Master script to run all five experiments sequentially."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp.exp_1_streak_analysis import run_exp1
from exp.exp_2_position_management import run_exp2
from exp.exp_3_price_prediction import run_exp3
from exp.exp_4_trading_simulation import run_exp4
from exp.exp_5_fee_sensitivity import run_exp5


if __name__ == "__main__":
    print("Running all experiments...")
    run_exp1()
    run_exp2()
    run_exp3()
    run_exp4()
    run_exp5()
    print("\nAll experiments completed. Results saved in results/ directory.")

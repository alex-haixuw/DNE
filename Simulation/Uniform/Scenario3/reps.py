import os
import subprocess

CONFIG = "config_block.yaml"   # scenario-1 config
SCENARIO = "S3"
R = 20                  # number of repetitions

def run_cmd(cmd, env=None):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)

def main():
    base_env = os.environ.copy()
    base_env["SCENARIO"] = SCENARIO

    for rep in range(1, R + 1):
        print(f"\n==============================")
        print(f"  Scenario {SCENARIO}, Rep {rep}")
        print(f"==============================")

        env = base_env.copy()
        env["REP"] = str(rep)

        # 1. simulate + fit FENDER (this overwrites simulated_*.npy)
        run_cmd(["python", "SFE_regime.py", "--config", CONFIG], env=env)

        # 2. LINE
        run_cmd(["python", "LINE.py", "--config", CONFIG], env=env)

        # 3. DeepWalk
        run_cmd(["python", "deepwalk_dynamic.py", "--config", CONFIG], env=env)

        # 4. Dynnode2vec
        run_cmd(["python", "dynnode2vec_dynamic.py", "--config", CONFIG], env=env)

        # 5. analysis: computes F1/AUC/NMI for all 4 methods and appends to CSV
        run_cmd(["python", "simanalysis.py", "--config", CONFIG], env=env)

    print(f"\nAll repetitions done. Results collected in results/results_{SCENARIO}.csv")

if __name__ == "__main__":
    main()

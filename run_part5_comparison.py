import random, math
import numpy as np
import matplotlib.pyplot as plt
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.core.callback import Callback
# from pymoo.core.mutation import Mutation
from pymoo.core.mixed import MixedVariableGA
# from copy import deepcopy
from pymoo.core.variable import Real, Integer, Choice, Binary, get
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
# from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.algorithms.moo.cmopso import CMOPSO

from pathlib import Path
import pandas as pd
from scipy.stats import kendalltau
from ecse541_benchmark import load_benchmark
import reference_front as rf
from error_models import LatencyCorruptor

latency = None
error = None
latency_error = None
op_to_id = [0 for e in range(5**6)]
def run_experiments(df: pd.DataFrame, ops: np.ndarray, out_dir: Path) -> pd.DataFrame:
    global op_to_idm, latency, error, latency_error
    true_front = rf.pareto_front(df)
    bounds = rf.front_bounds(true_front)
    print(f"Loaded {len(df):,} eligible networks | True Pareto front: {len(true_front)} networks")

    true_lat = df["latency"].to_numpy(dtype=np.float64)
    corruptor = LatencyCorruptor(true_lat, ops)

    # Latency ranges from 7.20 ms to 26.14 ms (median 15.00 ms).
    # Sweep matched RMSE levels in milliseconds across 10 standardized seeds.
    rmse_levels = [0.0, 0.15, 0.3, 0.5, 0.6, 0.75, 1, 1.25, 1.5, 1.75, 2, 3, 4, 5, 6, 7]
    modes = ["iid", "op_bias", "neighbor_shared"]
    seeds = range(10)
    # alg = "nsgaII"
    alg = "CMOPSO"

    # for _, row in df.iterrows():
    #     print(row)
    #     if (_ >3 ): exit(1)

    #produce reverse lookup table, since for some reason arch_id doesn't correspond to sum(op_i*5**i)
    for i, row in df.iterrows():
        val = int(row['op_0']*5*5*5*5*5+row['op_1']*5*5*5*5+row['op_2']*5*5*5+row['op_3']*5*5+row['op_4']*5+row['op_5'])
        op_to_id[val] = i

    for mode in modes:
        igd_plus = []
        recovery = []
        hv_ratio = []
        err = []
        for rmse in rmse_levels:
            for seed in seeds:
                col = f"est_lat_{mode}_{rmse}_{seed}"
                # clip_min=0.1 ensures strictly positive latency (required by reference_front.check_inputs)
                df[col] = corruptor.corrupt(
                    mode=mode, target_rmse=rmse, seed=seed, clip_min=0.1
                ) # has column headers
                #        arch_id      error    latency  op_0  op_1  op_2  op_3  op_4  op_5  est_lat_iid_0.0_0
                latency = df["latency"]
                error = df["error"]
                latency_error = df[col] - df["latency"]
                itr = search_alg()
                itr2 = itr.copy()
                #itr contains len(itr) pareto fronts, from iterations 0 to the final one
                for j in range(len(itr)):
                    cur_set = itr[j]
                    for i in range(len(cur_set)):
                        cur_id = op_to_id[5*5*5*5*5*cur_set[i][0]+5*5*5*5*cur_set[i][1]+5*5*5*cur_set[i][2]+5*5*cur_set[i][3]+5*cur_set[i][4]+cur_set[i][5]]
                        cur_set[i] = cur_id
                    itr[j] = rf.evaluate_selection(df, col, bounds=bounds, subset_ids=cur_set)

                if (1 == 2):
                    err_col = "error"
                    lat_col = "latency"
                    id_col = "arch_id"
                    view = df
                    fig, ax = plt.subplots(figsize=(7.5, 5))
                    ax.scatter(view[lat_col], view[err_col], s=3, c="#cfcfcf", label="All networks", rasterized=True)
                    t = rf.pareto_front(df, err_col, lat_col)
                    ax.step(t[lat_col], t[err_col], where="post", color="#1f4e8c", lw=1.6)
                    ax.scatter(t[lat_col], t[err_col], s=22, color="#1f4e8c", label=f"True front ({len(t)})", zorder=3)
                    
                    p = df[df.index.isin(itr2[-1])]
                    p = p[rf.pareto_mask(p['error'], p['latency'])] #keep only the pareto-optimal of what this iteration returned
                    miss = t[~t[id_col].isin(p[id_col])]
                    p2 = p[~p[id_col].isin(t[id_col])]#remove all elements already in the pareto front
                    ax.scatter(p2[lat_col], p2[err_col], s=34, facecolors="none", edgecolors="#c0392b",
                                lw=1.2, label=f"Picked with corrupted latency ({len(p2)})", zorder=4)
                    ax.scatter(miss[lat_col], miss[err_col], s=50, marker="x", color="#FF20DE",
                                lw=1.2, label=f"Missed front networks ({len(miss)})", zorder=5)
                    ax.set_xlabel("Latency (ms)")
                    ax.set_ylabel("CIFAR-100 validation error (%)")
                    ax.set_title("Reference Pareto front")
                    ax.legend(frameon=False, fontsize=9)
                    fig.tight_layout()
                    fig.savefig(Path(__file__).resolve().parent / "results" / "part5" / f"{col}.png", dpi=150)

                    plt.figure()
                    for key in itr[0].keys():
                        if (key in ["n_selected", "n_true_front", "n_evaluated", "precision", "near_recovery", "igd"]): continue
                        plt.plot([d[key] for d in itr], label=key)

                    plt.xlabel("Iteration")
                    plt.ylabel("Value")
                    plt.legend()
                    plt.grid()
                    plt.show()
                    print("exiting")
                    exit(1)
                err.append(rmse)
                igd_plus.append([d['igd_plus'] for d in itr])
                recovery.append([d['recovery'] for d in itr])
                hv_ratio.append([d['hv_ratio'] for d in itr])
                df.drop(columns=[col], inplace=True)
        plt.close('all')
        rmse_max = rmse_levels[-1]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        datasets = [igd_plus, recovery, hv_ratio]
        titles = ["IGD", "Recovery", "HV Ratio"]

        for ax, data, title in zip(axes, datasets, titles):
            for y, rmse in zip(data, err):
                ax.plot(y, color=plt.cm.plasma(math.sqrt(rmse / rmse_max)))

            ax.set_title(title)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("")
            ax.grid()
            if (title == "IGD"): ax.set_ylim(bottom=0, top=0.4)
            elif (title == "HV Ratio"): ax.set_ylim(bottom=0.4, top=1)
            else: ax.set_ylim(bottom=0, top=1)
            ax.set_xlim(left=0, right=150)

        plt.tight_layout()
        fig.savefig(Path(__file__).resolve().parent / "results" / "part5" / f"{alg}_{mode}.png", dpi=150)

        plt.close('all')
        fig, axes = plt.subplots(1, 2, figsize=(18, 5))
        titles = ["IGD Plus", "HV Ratio"]
        datasets = [igd_plus, hv_ratio]
        for ax, data, title in zip(axes, datasets, titles):
            for y, rmse in zip(data, err):
                ax.plot(y, color=plt.cm.plasma(math.sqrt(rmse / rmse_max)))

            ax.set_title(title)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("")
            ax.grid()
            if (title == "IGD Plus"): ax.set_ylim(bottom=0, top=0.15)
            elif (title == "HV Ratio"): ax.set_ylim(bottom=0.8, top=1)
            ax.set_xlim(left=0, right=20)

        plt.tight_layout()
        fig.savefig(Path(__file__).resolve().parent / "results" / "part5" / f"{alg}_{mode}_short.png", dpi=150)
                

def search_alg():
    problem = MyProblem()
    # algorithm = NSGA2(
    #     pop_size=100,
    #     sampling=IntegerRandomSampling(),
    #     crossover=SBX(prob=0.9, vtype=float, repair=RoundingRepair()),
    #     mutation=PM(vtype=float, repair=RoundingRepair())
    # )
    algorithm = CMOPSO(pop_size=100, sampling=IntegerRandomSampling(), repair=IntegerRepair())

    #result unused, used to prevent error with callback
    iter = []
    # temp2 = lambda x : 1 + 1#best.append(x.pop.get("F").min())
    def f(x):
        temporary = []
        for xp in x.pop:
            temporary.append(xp.X)
        iter.append(temporary)
        # print(len(iter))
    temp2 = lambda x : f(x)


    result = minimize(problem, algorithm,
             termination=None, seed=3, 
             verbose=False, display=None, callback=temp2, 
             return_least_infeasible=False, save_history=False)
    return iter


def evaluate (vec):
    # global op_to_id, latency, error, latency_error
    op = 5*5*5*5*5*vec[0] + 5*5*5*5*vec[1] + 5*5*5*vec[2] + 5*5*vec[3] + 5*vec[4] + vec[5]
    id = op_to_id[op]

    l = latency[id]
    l_err = latency_error[id]
    e = error[id]
    return (l + l_err), e

class MyProblem(Problem):
    def __init__(self):
        super().__init__(
            n_var=6,
            n_obj=2,
            xl=np.zeros(6),
            xu=np.full(6, 4),
            vtype=int
        )

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = np.array([evaluate(X[Q]) for Q in range(len(X))])

class IntegerRepair(RoundingRepair):
    def _do(self, problem, X, **kwargs):
        X = super()._do(problem, X, **kwargs)
        return np.clip(X, problem.xl, problem.xu).astype(int)

def load_team_dataframe(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load Part 1's verified benchmark into the DataFrame schema expected by Part 2."""
    bm = load_benchmark(data_dir)
    ids = np.asarray(bm.eligible_ids)
    obj = bm.objectives(ids)  # [:, 0] validation error (%), [:, 1] GPU batch latency (ms)
    ops = np.array([bm.architectures[int(i)].operations for i in ids], dtype=np.int64)

    df = pd.DataFrame({
        "arch_id": ids,
        "error": obj[:, 0],
        "latency": obj[:, 1],
    })
    for j in range(6):
        df[f"op_{j}"] = ops[:, j]
    return df, ops

def main():
    root = Path(__file__).resolve().parent
    out_dir = root / "results" / "part5"
    out_dir.mkdir(exist_ok=True)
    df, ops = load_team_dataframe(root / "data")
    results_df = run_experiments(df, ops, out_dir)

if __name__ == "__main__":
    main()
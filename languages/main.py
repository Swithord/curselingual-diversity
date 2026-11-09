import numpy as np
import pandas as pd
from math import comb
from tqdm import tqdm
from itertools import combinations
from functools import lru_cache
from src.querying import IslandsTypologicalDistanceTool
import matplotlib.pyplot as plt
import pandas as pd

# mapping of iso 639-2 codes to glottocodes
langs = {
    "en": "stan1293",
    "es": "stan1288",
    "de": "stan1295",
    "fr": "stan1290",
    "it": "ital1282",
    "pt": "port1283",
    "pl": "poli1260",
    "nl": "dutc1256",
    "tr": "nucl1301",
    "cs": "czec1258",
    "vi": "viet1252",
    "hu": "hung1274",
    "ro": "roma1327",
    "sv": "swed1254",
    "fi": "finn1318",
    "da": "dani1285",
    "no": "norw1258",
    "sk": "slov1269",
    "lt": "lith1251",
    "ca": "stan1289",
    "id": "indo1316",
    "et": "esto1258",
    "sl": "slov1268",
    "lv": "latv1249",
    "sq": "tosk1239",
    "az": "nort2697",
    "is": "icel1247",
    "gl": "gali1258",
    "eu": "basq1248",
    "af": "afri1274",
}
typological_distance = IslandsTypologicalDistanceTool('data/URIELPlus_Union_SoftImpute.csv', 'data/islands.pkl')


@lru_cache(maxsize=None)
def pair_distance(a: str, b: str) -> float:
    """queries & caches typological distance. takes in iso codes (not glottocodes!)"""
    a, b = sorted((a, b))
    return typological_distance.query_distance(langs[a], langs[b])


def mean_pairwise_distance(iso_codes: list[str]) -> float:
    """computes mpd over a collection of languages"""
    codes = sorted(set(iso_codes))
    assert all([c for c in codes if c not in langs])

    distances = []
    for a, b in combinations(codes, 2):
        d = pair_distance(a, b)
        distances.append(d)

    return sum(distances) / len(distances)


def calculate_groups(ks: tuple[int]):
    """gets all possible combinations for each k, calculates mpd and stores it in a csv file"""
    for k in ks:
        rows = [
            (",".join(g), mean_pairwise_distance(g))
            for g in tqdm(
                list(combinations(sorted(set(langs)), k)),
                desc=f"k={k}",
                total=comb(len(set(langs)), k)
            )
        ]
        pd.DataFrame(rows, columns=["languages", "mpd"]).to_csv(f"groups_k={k}.csv")


def sample_groups(ks: tuple[int], n: int):
    """samples n groups from each (k, diversity level). diversity determined by quantiles"""
    assert n >= 1

    pair_d = np.array([pair_distance(a, b) for a, b in combinations(sorted(set(langs)), 2)])
    q1, q2 = np.quantile(pair_d, [1 / 3, 2 / 3])
    intervals = {
        "low": (-np.inf, q1),
        "medium": (q1, q2),
        "high": (q2, np.inf),
    }

    rows = []
    for k in ks:
        df = pd.read_csv(f"groups_k={k}.csv")
        for level, (lo, hi) in intervals.items():
            cands = df[(df["mpd"] >= lo) & (df["mpd"] < hi)].sample(frac=1, random_state=0)
            langs_arr, mpd_arr = cands["languages"].to_numpy(), cands["mpd"].to_numpy()

            # a greedy algorithm to pick the group giving the highest language coverage
            picked = [0]
            covered = set(langs_arr[0].split(","))
            for _ in range(n - 1):
                best, best_new = None, -1
                for i, s in enumerate(langs_arr):
                    if i in picked:
                        continue
                    new = len(set(s.split(",")) - covered)
                    if new > best_new:
                        best, best_new = i, new
                        if new == k:
                            break
                picked.append(best)
                covered |= set(langs_arr[best].split(","))

            for rep, i in enumerate(picked):
                rows.append({"k": k, "level": level, "rep": rep,
                             "mpd": mpd_arr[i], "languages": langs_arr[i]})

    pd.DataFrame(rows).to_csv("groups.csv", index=False)


if __name__ == '__main__':
    ks = (2, 4, 8)
    calculate_groups(ks)
    sample_groups(ks, 5)

    groups = pd.read_csv("groups.csv")
    groups["lang_list"] = groups["languages"].str.split(",")

    counts = (
        groups.groupby(["k", "level"])["lang_list"]
        .apply(lambda ls: len(set().union(*map(set, ls))))
        .unstack()[["low", "medium", "high"]]
    )

    fig, ax = plt.subplots()
    im = ax.imshow(counts, cmap="Blues")
    ax.set_xticks(range(3), counts.columns)
    ax.set_yticks(range(len(counts)), counts.index)
    ax.set_xlabel("Diversity level")
    ax.set_ylabel("k")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, counts.iat[i, j], ha="center", va="center")
    fig.colorbar(im, label="Distinct languages")
    plt.show()

    counts = {}
    for index, row in groups.iterrows():
        for lang in row['lang_list']:
            if lang in counts:
                counts[lang] += 1
            else:
                counts[lang] = 1
    print(f'Per-language count: {counts}')

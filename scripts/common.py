import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return yaml.safe_load(f)


def path(*p):
    return os.path.join(ROOT, *p)


def languages():
    return load_yaml("configs/languages.yaml")["languages"]


def tokenizer_cfg():
    return load_yaml("configs/tokenizer.yaml")


def select_languages(groups=None, langs=None):
    """Languages for a run.
    langs:  explicit comma list ("en,de,fi") -> used as is.
    groups: comma list of group ids from configs/groups.yaml ("k4_low,k4_high") -> their union.
    neither: every language in configs/languages.yaml (the project's working list)."""
    known = languages()
    if langs:
        out = langs.split(",")
    elif groups:
        gfile = tokenizer_cfg()["corpus"]["groups_file"]
        if not os.path.exists(path(gfile)):
            raise SystemExit(f"{gfile} not found; run scripts/select_language_groups.py or use --langs")
        g = load_yaml(gfile)
        missing = [x for x in groups.split(",") if x not in g["groups"]]
        if missing:
            raise SystemExit(f"unknown groups {missing}; available: {list(g['groups'])}")
        out = sorted({l for x in groups.split(",") for l in g["groups"][x]["languages"]})
    else:
        out = list(known)
    bad = [l for l in out if l not in known]
    if bad:
        raise SystemExit(f"languages not in configs/languages.yaml: {bad}")
    return out


def add_selection_args(ap):
    ap.add_argument("--groups", default=None, help="comma list of group ids from configs/groups.yaml")
    ap.add_argument("--langs", default=None, help="comma list of language codes (overrides --groups)")

from beir import util
from beir.datasets.data_loader import GenericDataLoader

def load(name, split):
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    path = util.download_and_unzip(url, "data")
    return GenericDataLoader(path).load(split=split)  # corpus, queries, qrels

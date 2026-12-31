from causalquant.config import all_tickers, load_config, sector_map


def test_universe_config():
    config = load_config("configs/universe.yaml")

    assert isinstance(config["tickers"], list)
    assert len(config["tickers"]) == 5
    assert isinstance(config["data"]["start"], str)


def test_all_tickers_flattens_sectors():
    cfg = {"tickers": {"A": ["X.NS", "Y.NS"], "B": ["Z.NS"]}}
    assert all_tickers(cfg) == ["X.NS", "Y.NS", "Z.NS"]
    assert sector_map(cfg)["Z.NS"] == "B"


def test_all_tickers_accepts_plain_list():
    assert all_tickers({"tickers": ["X.NS", "Y.NS"]}) == ["X.NS", "Y.NS"]


def test_universe_v2_has_no_duplicates():
    tickers = all_tickers(load_config("configs/universe_v2.yaml"))
    assert len(tickers) == len(set(tickers))


def test_all_tickers_accepts_a_plain_list():
    assert all_tickers({"tickers": ["B.NS", "A.NS"]}) == ["A.NS", "B.NS"]

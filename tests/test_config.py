from causalquant.config import load_config


def test_universe_config():
    config = load_config("configs/universe.yaml")

    assert isinstance(config["tickers"], list)
    assert len(config["tickers"]) == 5
    assert isinstance(config["data"]["start"], str)

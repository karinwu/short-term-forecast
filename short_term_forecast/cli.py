"""
The ``stf`` command line:

    stf data                        download the German 2019 data from OPSD
    stf train --model temporalgnn   tune, train and score one model
    stf export                      write results/ from the latest MLflow runs
    stf all                         both models, then export; downloads data
                                    if missing
"""

import argparse
import logging
import os
import warnings

import short_term_forecast.data.constants as c

N_TRIALS = 10


def _quiet() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Third-party notices that say nothing about this run.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", module="pytorch_lightning.*")
    warnings.filterwarnings("ignore", module="lightning_utilities.*")
    warnings.filterwarnings("ignore", message="Any type hint is inferred")
    for name in ("lightning.pytorch", "pytorch_lightning", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stf",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("export", help="write results/ from MLflow")
    data = commands.add_parser("data", help="download the OPSD data")
    data.add_argument("--source", help="URL or path of the OPSD 60-minute CSV")

    for name, text in (
        ("train", "tune, train and score one model"),
        ("all", "tune, train and score every model"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--n-trials", type=int, default=N_TRIALS)
    commands.choices["train"].add_argument(
        "--model", required=True, choices=("neuralprophet", "temporalgnn")
    )

    args = parser.parse_args(argv)
    _quiet()
    from short_term_forecast.data import opsd

    if args.command == "data":
        path = opsd.download(*([args.source] if args.source else []))
        print(f"wrote {path}")
        return

    if args.command == "export":
        from short_term_forecast.export import export

        print(f"wrote {export()}")
        return

    from short_term_forecast.training import MODELS, train

    if args.command == "all" and not c.DATA_FILE.exists():
        opsd.download()
    models = MODELS if args.command == "all" else (args.model,)
    for model in models:
        metrics = train(model, args.n_trials)
        print(
            f"{model} backtest: RMSE {metrics['RMSE']:,.0f} MW, "
            f"net load RMSE {metrics['net_load_RMSE']:,.0f} MW"
        )
    if args.command == "all":
        from short_term_forecast.export import export

        print(f"wrote {export()}")


if __name__ == "__main__":
    main()

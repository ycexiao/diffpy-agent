import argparse
from agentic_diffpy.shell_ui import DiffPyTUI


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="diffpy-code",
        description="Generate diffpy-cmi scripts using agentic workflow.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # UI command (default)
    ui_parser = subparsers.add_parser(
        "ui",
        help="Launch interactive UI (default)",
    )
    
    args = parser.parse_args()
    
    # Default to UI if no command specified
    if args.command is None or args.command == "ui":
        DiffPyTUI().run()


if __name__ == "__main__":
    main()

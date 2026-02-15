"""
Entry point for the MTMC Vehicle Re-ID product.
Usage:
    python -m mtmc_product.run --config mtmc_product/config.yaml
"""
import argparse
import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Multi-Camera Vehicle Re-ID Dashboard")
    parser.add_argument(
        "--config", "-c",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
        help="Path to config YAML (default: mtmc_product/config.yaml)",
    )
    parser.add_argument("--host", default=None, help="Override web host")
    parser.add_argument("--port", type=int, default=None, help="Override web port")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    from mtmc_product.web.app import create_app

    app = create_app(config_path=args.config)
    cfg = app.config["MTMC_CFG"]

    host = args.host or cfg.get("web", {}).get("host", "0.0.0.0")
    port = args.port or cfg.get("web", {}).get("port", 5000)

    print(f"\n{'='*60}")
    print(f"  MTMC Vehicle Re-ID Dashboard")
    print(f"  Open http://localhost:{port} in your browser")
    print(f"{'='*60}\n")

    app.run(host=host, port=port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()

"""Audit the final experimental inputs without running inverse solvers."""
from common import ROOT, parser
from inventory import resolve

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--dataset", default=ROOT / "data/Localize-MI", type=type(ROOT))
    args = ap.parse_args()
    result = resolve(args.dataset.resolve(strict=True), args.output)
    print(f"Audited {len(result['jobs']):,} jobs across {len(result['counts'])} participants")

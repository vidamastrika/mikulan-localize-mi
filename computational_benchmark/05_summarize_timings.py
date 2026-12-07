"""Generate method, scenario, participant, stage, and execution summaries."""
from common import parser
from summary import summarize

if __name__ == "__main__":
    summarize(parser(__doc__).parse_args().output)

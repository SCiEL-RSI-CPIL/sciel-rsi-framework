# EVOLVE-BLOCK-START
from sciel.population import population
from sciel.task import asset, keep

obp = asset("obp")


def adversary():
    """
    An adversary for online bin packing: a tree of batches of identical items, stoppable after any batch, whose
    certified lower bound on the asymptotic competitive ratio is as large as possible.

    Returns:
        {"levels": m, "root": node}, node = {"name", "size", "count", "split", "cuts", "children"} as in obp.
    """
    best = None
    for entry in population():
        try:
            best = entry["output"]["adversary"]
            obp.Tree(best)
            break
        except (ValueError, KeyError, TypeError):
            best = None
    if best is None:
        best = obp.yao()
    keep(best)
    return best


# EVOLVE-BLOCK-END

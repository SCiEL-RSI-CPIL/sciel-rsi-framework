# EVOLVE-BLOCK-START
from sciel.population import population
from sciel.task import asset, keep

sidon = asset("sidon")


def candidate():
    """
    A ladder of integer (4,5)-sets from one self-similar family whose largest Sidon subset is as small a share of the
    set as possible, read by its law of growth: the slope of h(S) against |S|.

    Returns:
        {"members": [[int, ...], ...]}: 1 to 8 sets of at most 200 distinct integers each, in growing order.
    """
    for entry in population():
        try:
            best = sidon.load(entry["output"])
            keep(best)
            return best
        except (ValueError, KeyError, TypeError):
            continue
    ladder = sidon.family([0, 1, 2], [(6, 5)], steps=59)
    best = {"members": [ladder[k] for k in (4, 9, 19, 39, 59)]}
    keep(best)
    return best


# EVOLVE-BLOCK-END

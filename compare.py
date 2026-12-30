# Rank measured print profiles by strength per gram.
#
# Role: given physical coupon results, keep only profiles whose weakest observed
# load meets a caller-chosen minimum (the README example uses 45 N including
# margin) and sort the survivors by the heaviest mass recorded for that profile.
# The studio UI and the MCP tool compare_strength both call rank(). This file
# does not slice, weigh, or talk to a printer; it only reads CSV-shaped rows.
#
# CSV columns expected by the CLI: profile, grams, newtons. Each profile name
# identifies one full layout, orientation and settings combination. Grams must
# include supports and other sacrificial material so like is compared with like.
# The CLI prints the list of tuples, or the string "No passing profile".
import csv
import sys


def rank(rows, minimum):
    """Keep profiles whose every sample meets minimum newtons, lightest first.

    Inputs:
      rows: iterable of mappings with keys profile, grams, newtons.
      minimum: positive finite load threshold in newtons, already including
        any safety margin the caller wants.
    Outputs:
      list of tuples (worst_grams, profile, weakest_newtons, sample_count)
      sorted by ascending worst_grams. Empty list if nothing passes.
    Side effects: none. Raises ValueError on a non-positive minimum or on a
    non-finite / non-positive mass / negative load.
    Units: grams and newtons as recorded; this function does not convert.
    """
    if not 0 < minimum < float('inf'):
        raise ValueError("Set a positive target including safety margin")
    groups = {}
    for row in rows:
        grams, load = float(row['grams']), float(row['newtons'])
        # Mass must be strictly positive; a zero-newton sample is allowed so a
        # failed coupon can still knock a profile out via the min() check.
        if not (0 < grams < float('inf') and 0 <= load < float('inf')):
            raise ValueError('Invalid measurement')
        groups.setdefault(row['profile'], []).append((grams, load))
    # A profile passes only if its weakest sample is at least the threshold.
    # The reported mass is the heaviest sample, so a lucky light print cannot
    # hide a heavier repeat. Sample count is returned so single tests can be
    # flagged by the caller; this function itself does not reject n=1.
    return sorted((max(g for g, _ in runs), name, min(f for _, f in runs), len(runs))
                  for name, runs in groups.items() if min(f for _, f in runs) >= minimum)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        print(rank(csv.DictReader(stream), float(sys.argv[2])) or 'No passing profile')

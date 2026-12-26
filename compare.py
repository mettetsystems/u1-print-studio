import csv
import sys


def rank(rows, minimum):
    if not 0 < minimum < float('inf'):
        raise ValueError("Set a positive target including safety margin")
    groups = {}
    for row in rows:
        grams, load = float(row['grams']), float(row['newtons'])
        if not (0 < grams < float('inf') and 0 <= load < float('inf')):
            raise ValueError('Invalid measurement')
        groups.setdefault(row['profile'], []).append((grams, load))
    return sorted((max(g for g, _ in runs), name, min(f for _, f in runs), len(runs))
                  for name, runs in groups.items() if min(f for _, f in runs) >= minimum)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        print(rank(csv.DictReader(stream), float(sys.argv[2])) or 'No passing profile')

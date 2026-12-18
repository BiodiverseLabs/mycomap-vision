"""The kinds of life the test tells apart, from an iNaturalist taxon."""
import numpy as np
from common import (ANIMALS, BRYOPHYTA, FUNGI, HORNWORTS, INSECTS, LECANOROMYCETES,
                    MARCHANTIOPHYTA, PLANTS, PROTOZOA, SPIDERS)

KINDS = ("plants", "mosses and liverworts", "lichens", "fungi", "slime molds", "insects",
         "spiders", "other animals", "other life")
BROAD = {"plants": "plant", "mosses and liverworts": "plant", "lichens": "fungus",
         "fungi": "fungus", "slime molds": "slime mold", "insects": "animal",
         "spiders": "animal", "other animals": "animal", "other life": "other"}
BRYO = {BRYOPHYTA, MARCHANTIOPHYTA, HORNWORTS}


def kind(taxon, taxa, kept={}):
    if taxon not in kept:
        line = {taxon, *taxa[taxon][2]} if taxon in taxa else set()
        kept[taxon] = ("mosses and liverworts" if line & BRYO else "plants" if PLANTS in line
                       else "lichens" if LECANOROMYCETES in line else "fungi" if FUNGI in line
                       else "slime molds" if PROTOZOA in line else "insects" if INSECTS in line
                       else "spiders" if SPIDERS in line else "other animals" if ANIMALS in line
                       else "other life")
    return kept[taxon]


def kinds_of(ids, taxa):
    return np.array([[kind(int(t), taxa) for t in row] for row in ids], dtype=object)

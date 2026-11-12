"""
    File with multiple plotting utils functions to deploy in our notebooks and scripts
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import defaultdict
from munch import Munch

class Plots:

    def __init__(self):
        self._set_base_plotting_configs()
        self._create_palettes()

    def _set_base_plotting_configs(self):
        """
            Base function, imported in all plotting functions, to set the style and some base configurations for all the plots in the project. This way we ensure a consistent visual identity across all our visualizations.
        """
        # Set the style for the plots and some base configurations
        sns.set_style("ticks")
        # Set default figure size
        plt.rcParams['figure.figsize'] = (10, 6)
        # Set text sizes
        plt.rcParams['axes.titlesize'] = 18
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['xtick.labelsize'] = 12
        plt.rcParams['ytick.labelsize'] = 12
        plt.rcParams['legend.fontsize'] = 12
        plt.rcParams['font.size'] = 16
        plt.rcParams['axes.linewidth'] = 1.0
        # Use LaTeX for rendering text
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = 'CMU'
        plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

    def _create_palettes(self):
        """
            Function that will automatically create color palettes for our plots
        """
        self.palettes = Munch()
        self.palettes.blue_palette = sns.color_palette("Blues", 8)
        self.palettes.red_palette = sns.color_palette("Reds", 8)
        self.palettes.green_palette = sns.color_palette("Greens", 8)
        self.palettes.grey_palette = sns.color_palette("Greys", 8)
        self.palettes.yellow_palette = sns.color_palette("YlOrBr", 8)
        self.palettes.custom_palette = [self.palettes.blue_palette[6], self.palettes.blue_palette[2], self.palettes.red_palette[5], self.palettes.red_palette[2], self.palettes.green_palette[5], self.palettes.green_palette[2], self.palettes.grey_palette[7], self.palettes.grey_palette[2]]
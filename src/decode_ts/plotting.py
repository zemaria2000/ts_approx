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


    #####################################################################################
    ############################## PLOTTING TREE FUNCTIONS ##############################
    #####################################################################################

    # Function to compute the coordinates for each tree node, given the parent-child relationships
    def compute_tree_layout(self, parents: list, level_spacing: int = 5, horiz_spacing: int = 4):
        """
            Computing the coordinates for each tree node.
            Args:
                - parents (list): list with the parent node identifiers
                - level_spacing (int): parameter for plotting/scaling purposes
                - horiz_spacing (int): parameter for plotting/scaling purposes
            Returns:
                - coords (dict): dictionary with a node identifier and a tuple indicating the data coords in the target plot
        """

        children = defaultdict(list)
        for i, p in enumerate(parents):
            if p != -1:
                children[p].append(i)

        coords, current_x = {}, 0

        def assign_coords(node, depth=0):
            nonlocal current_x
            if node not in children or len(children[node]) == 0:
                coords[node] = (current_x, -depth * level_spacing)
                current_x += horiz_spacing
                return coords[node][0]
            xs = [assign_coords(c, depth + 1) for c in children[node]]
            x_center = (min(xs) + max(xs)) / 2
            coords[node] = (x_center, -depth * level_spacing)
            return x_center

        root = [i for i, p in enumerate(parents) if p is None][0]
        assign_coords(root)
        return coords

    # # Function that draws each box
    # def draw_tree_nodes_and_edges(self, ax, coords: dict, parent_list: list, labels: list, face_colors: list, text_colors: list):
    #     """
    #         Drawing each node box
    #         Args:
    #             - ax: figure axis object
    #             - coords (dict): dictionary with a node identifier and a tuple indicating the data coords in the target plot
    #             - parent_list (list): list with all the parent nodes
    #             - labels (list): list with the texts to be input to each node box
    #             - face_colors (list): list with all the colors for the nodes
    #             - text_colors (list): list with the text colors for each node
    #     """

    #     for i in range(len(parent_list)):
    #         x, y = coords[i]
    #         # Node
    #         ax.text(
    #             x, y, labels[i], ha="center", va="center",
    #             color=text_colors[i],
    #             bbox=dict(boxstyle="round,pad=0.3",
    #                     facecolor=face_colors[i], edgecolor="black")
    #         )
    #         # Edge
    #         if parent_list[i] != None and parent_list[i] != -1:
    #             px, py = coords[parent_list[i]]
    #             ax.plot([px, x], [py, y], 'k-', linewidth=1)

    def get_time_segments_data(self, tree):
        """
        Returns plotting data for each node.
        For non-leaf nodes, returns None.
        """
        ts_data = []

        for idx in range(len(tree.LEAF)):
            if tree.LEAF[idx] == 0:
                ts_data.append(None)
                continue

            start, end = tree.CURRENT_INDICES[idx]
            spline = tree.SPLINES[idx]

            x_vals = np.linspace(start - start, end - start, num=(end - start) * 10 + 1)
            # NOTE: the x values for the spline should be relative to the start of the segment
            preds = spline(x_vals)

            ts_data.append({
                "start": start,
                "end": end,
                "x": x_vals + start,  # Shift back to original time coordinates
                "y": preds
            })

        return ts_data

    def draw_tree_nodes_and_edges(self, ax,
                                coords,
                                parents,
                                labels,
                                face_colors,
                                text_colors):
        """
        Draw tree edges and node text boxes.

        Returns:
            dict: {node_idx: text_artist}
        """
        text_artists = {}

        # Draw edges
        for child_idx, parent_idx in enumerate(parents):
            if parent_idx == -1 or parent_idx is None:
                continue

            x_child, y_child = coords[child_idx]
            x_parent, y_parent = coords[parent_idx]

            ax.plot(
                [x_parent, x_child],
                [y_parent, y_child],
                color='black',
                linewidth=1.0,
                zorder=1
            )

        # Draw nodes
        for idx, (x, y) in coords.items():
            txt = ax.text(
                x, y, labels[idx],
                ha='center',
                va='center',
                color=text_colors[idx],
                fontsize=20,
                linespacing=1.15,
                bbox=dict(
                    boxstyle='round,pad=0.6',
                    facecolor=face_colors[idx],
                    edgecolor='black',
                    linewidth=1.0
                ),
                zorder=2
            )
            text_artists[idx] = txt

        return text_artists

    def add_plot_below_leaf(self, fig,
                            ax,
                            txt,
                            x_vals,
                            y_vals,
                            spline,
                            xlim=None,
                            ylim=None,
                            width_scale=1.2,
                            height_scale=0.9,
                            gap_scale=0.15):
        """
        Add a mini plot below a leaf node.

        Args:
            fig, ax: matplotlib figure and axis
            txt: text artist corresponding to the node
            x_vals, y_vals: curve to plot
            spline: the spline object for the current segment (used to extract coefficients for polynomial expression)
            xlim: optional tuple for x-axis limits
            width_scale: plot width relative to node box width
            height_scale: plot height relative to node box height
            gap_scale: vertical gap relative to node box height
        """
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # Node bbox in figure coordinates
        bbox_fig = txt.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
        x0, y0, w, h = bbox_fig.bounds

        mini_width = width_scale * w
        mini_height = height_scale * h
        gap = gap_scale * h

        # Center plot below node box
        left = x0 + w / 2 - mini_width / 2
        bottom = y0 - gap - mini_height

        # Keep inside figure bounds
        # left = max(0.01, min(left, 0.99 - mini_width))
        bottom = max(0.01, bottom)

        mini_ax = fig.add_axes([left, bottom, mini_width, mini_height])
        mini_ax.plot(x_vals, y_vals, color='black', linewidth=1.2)

        if xlim is not None:
            mini_ax.set_xlim(*xlim)
        if ylim is not None:
            mini_ax.set_ylim(*ylim)

        # mini_ax.set_xticks([])
        # mini_ax.set_yticks([])

        for spine in mini_ax.spines.values():
            spine.set_linewidth(0.8)

        # Adding also the polynomial expression below the plot
        poly_expr = f"y(t) = {spline.c[0]:.2f}" if np.round(spline.c[0], 2) != 0.00 else "y(t) = "
        for i in range(1, len(spline.c)):
            coeff = spline.c[i]
            if coeff >= 0:
                if i == 1:
                    poly_expr += f" + {coeff:.2f}$t$"
                else:
                    poly_expr += f" + {coeff:.2f}$t^{i}$"
            else:
                if i == 1:
                    poly_expr += f" - {abs(coeff):.2f}$t$"
                else:
                    poly_expr += f" - {abs(coeff):.2f}$t^{i}$"
        mini_ax.text(0.5, -0.37, poly_expr, ha='center', va='top', fontsize=11, transform=mini_ax.transAxes)

        return mini_ax

    def plot_tree(self, tree,
                level_spacing: int = 4,
                plot_splines: bool = False):
        """
        Plot the spline representation as a tree structure.

        Args:
            tree: tree object
            level_spacing (int): scaling parameter for figure height
            plot_splines (bool): whether to plot spline mini-graphs below leaf nodes

        Returns:
            fig, ax
        """

        plt.rcParams['text.usetex'] = True
        plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

        # Retrieve node coordinates
        coords = self.compute_tree_layout(tree.PARENT)

        # Create node labels/colors
        face_colors, text_colors, labels = [], [], []

        for i in range(len(tree.LEAF)):
            face_colors.append(self.palettes.blue_palette[1] if tree.LEAF[i] == 0 else self.palettes.red_palette[1])
            text_colors.append('black')

            label = f'Node {i}\n'
            if tree.LEAF[i] == 0:
                label += (
                    f'Split idx: {tree.SPLIT_IDX[i]}\n'
                    f'Current idxs: ({tree.CURRENT_INDICES[i][0]}, {tree.CURRENT_INDICES[i][1]})'
                )
            else:
                label += (
                    f'Current idxs: ({tree.CURRENT_INDICES[i][0]}, {tree.CURRENT_INDICES[i][1]})\n'
                    f'Pol. deg: {int(tree.DEGREE[i])}\n'
                    f'MSE: {tree.MSE[i]:.4f}'
                )

            labels.append(label)

        # Figure sizing
        depths = max(tree.DEPTH) + 1
        fig_height = depths * (level_spacing / 2)

        if plot_splines:
            fig_height *= 1.20  # extra vertical room

        x_values = [x for x, _ in coords.values()]
        fig_width = max(8, (max(x_values) - min(x_values)) * 1.25)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        # Draw tree and keep node text artists
        text_artists = self.draw_tree_nodes_and_edges(
            ax=ax,
            coords=coords,
            parents=tree.PARENT,
            labels=labels,
            face_colors=face_colors,
            text_colors=text_colors
        )

        x_min = min(x_values)
        x_max = max(x_values)

        x_margin = 1.5

        ax.set_xlim(
            x_min - x_margin,
            x_max + x_margin
        )

        ax.axis('off')

        # Reserve some bottom margin so the mini-plots fit
        if plot_splines:
            fig.subplots_adjust(bottom=0.18, top=0.95, left=0.03, right=0.97)
        else:
            fig.subplots_adjust(top=0.95, left=0.03, right=0.97)

        # Add spline mini-plots below leaves
        if plot_splines:
            ts_data = self.get_time_segments_data(tree)

            leaf_data = [data for data in ts_data if data is not None]
            global_ymin = min(np.min(data["y"]) for data in leaf_data)
            global_ymax = max(np.max(data["y"]) for data in leaf_data)

            # Small margin so curves do not touch the axes
            y_range = global_ymax - global_ymin
            if y_range > 0:
                y_padding = 0.05 * y_range
            else:
                y_padding = 1.0

            global_ylim = (
                global_ymin - y_padding,
                global_ymax + y_padding
            )

            fig.canvas.draw()

            for idx in range(len(tree.LEAF)):
                if tree.LEAF[idx] != 1:
                    continue

                data = ts_data[idx]
                txt = text_artists[idx]

                self.add_plot_below_leaf(
                    fig=fig,
                    ax=ax,
                    txt=txt,
                    x_vals=data["x"],
                    y_vals=data["y"],
                    spline = tree.SPLINES[idx],
                    xlim=(data["start"], data["end"]),
                    ylim=global_ylim,
                    width_scale=1.15,   # 1.2 times node-box width
                    height_scale=1.,  # can be tuned
                    gap_scale=0.3     # light vertical spacing
                )

        return fig, ax


    #####################################################################################
    ################################# TIME SERIES PLOTS #################################
    #####################################################################################

    def plot_predictions(self, x, y_pred, y_true = None ,
                         split_points: list = None,
                         **kwargs):
        """
            Function to plot the original time series and the predicted values from the spline approximation, in a single plot. This will be useful to visually evaluate the performance of our spline approximation.
            Args:
                - x: array with the time steps
                - y_true: array with the original time series values
                - y_pred: array with the predicted values from the spline approximation
                - split_points: list with the split points to be plotted as vertical lines in the plot (optional)
                - kwargs: additional keyword arguments for the plot (e.g., title, labels, etc.)
        """
        fig, ax = plt.subplots(figsize = (12, 4) if kwargs.get('figsize') is None else kwargs.get('figsize'))
        # y_true
        if y_true is not None and (y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[0] == 1)):
            y_true = y_true.flatten()
            ax.plot(x, y_true, label = 'Original Time Series', 
                    color = self.palettes.blue_palette[6] if kwargs.get('orig_color') is None else kwargs.get('orig_color'), linewidth = 1)
        elif y_true is not None and y_true.ndim == 2:
            for i in range(y_true.shape[0]):
                ax.plot(x, y_true[i, :], label = 'Original Time Series' if i == 0 else None,
                        color = self.palettes.blue_palette[6] if kwargs.get('orig_color') is None else kwargs.get('orig_color'), alpha = 0.3, linewidth = 1)
        # y_pred
        ax.plot(x, y_pred, label = 'Spline Approximation',
                color = self.palettes.red_palette[6] if kwargs.get('pred_color') is None else kwargs.get('pred_color'), linewidth = 2)
        # split points
        if split_points is not None:
            for sp in split_points:
                ax.axvline(x = sp, color = self.palettes.grey_palette[5], linestyle = '--', linewidth = 0.7)
        
        ax.legend()
        ax.set_xlabel(kwargs.get('xlabel', 'Time'))
        ax.set_ylabel(kwargs.get('ylabel', 'Value'))

        return fig, ax




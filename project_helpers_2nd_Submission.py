"""The plot colors of the group's notebooks."""

# the three colors used in every plot
PLOT_BLUE = "#2a78d6"
PLOT_GREY = "#52514e"
PLOT_RED = "#e34948"
DIVERGING = [PLOT_BLUE, "#f0efec", PLOT_RED]   # negative, zero in light gray, positive


def diverging_cmap():
    """The blue - light gray - red color map of the correlations."""
    from matplotlib.colors import LinearSegmentedColormap   # imported here, only where a color map is drawn
    return LinearSegmentedColormap.from_list("blue_gray_red", DIVERGING)

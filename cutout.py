"""Tell whether a picture already has its background removed."""


def has_cutout(picture, minimum=0.01):
    """True when a real share of an RGBA picture is see-through.

    A crop with a faint edge column, or a few stray pixels, still has its
    background behind it and must go through the background remover.
    """
    histogram = picture.getchannel("A").histogram()
    return sum(histogram[:33]) >= minimum * picture.width * picture.height

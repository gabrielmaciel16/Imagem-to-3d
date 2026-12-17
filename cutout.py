"""Tell whether a picture already has its background removed, and remove it if not."""

_session = None


def has_cutout(picture, minimum=0.01):
    """True when a real share of an RGBA picture is see-through.

    A crop with a faint edge column, or a few stray pixels, still has its
    background behind it and must go through the background remover.
    """
    histogram = picture.getchannel("A").histogram()
    return sum(histogram[:33]) >= minimum * picture.width * picture.height


def session():
    """One U2-Net session on the processor.

    rembg's default asks for the GPU first; without the matching CUDA
    libraries it falls back to a processor session that runs about 35 times
    slower than one created for the processor, and it would also take video
    memory from the 3D models when it does work.
    """
    global _session
    if _session is None:
        import rembg

        _session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
    return _session


def remove_background(picture):
    import rembg

    return rembg.remove(picture.convert("RGB"), session=session(), bgcolor=[255, 255, 255, 0]).convert("RGBA")


def ensure_cutout(picture):
    """The picture itself when its background is already gone, otherwise a cut-out copy."""
    return picture if picture.mode == "RGBA" and has_cutout(picture) else remove_background(picture)

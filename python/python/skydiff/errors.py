"""What can go wrong, told apart so that a program can decide what to try again."""


class SkydiffError(Exception):
    """Any error of this package that depends on the images or the machine."""


class InputError(SkydiffError, ValueError):
    """The images, PSFs, headers or settings cannot be used as they are."""


class FitError(SkydiffError, ValueError):
    """The pixels to fit are too few, or do not determine the kernel."""


class GpuError(SkydiffError, RuntimeError):
    """The GPU failed or has too little memory; the same images may work later."""

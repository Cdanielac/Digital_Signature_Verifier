from PIL import Image, ImageOps


class PadToSquare:
    """Rellena una imagen PIL con blanco hasta hacerla cuadrada, centrando el contenido.

    Se aplica ANTES de Resize((224, 224)) para evitar que las firmas (300x200) se
    estiren. Reutilizable desde el backend si se adopta en producción.
    """

    def __init__(self, fill=255):
        self.fill = fill

    def __call__(self, img):
        ancho, alto = img.size
        lado = max(ancho, alto)
        if ancho == alto:
            return img
        pad_x, pad_y = lado - ancho, lado - alto
        # (izq, arriba, der, abajo): el sobrante impar va a la derecha/abajo
        borde = (pad_x // 2, pad_y // 2, pad_x - pad_x // 2, pad_y - pad_y // 2)
        fill = (self.fill,) * len(img.getbands()) if len(img.getbands()) > 1 else self.fill
        return ImageOps.expand(img, border=borde, fill=fill)

    def __repr__(self):
        return f"{self.__class__.__name__}(fill={self.fill})"

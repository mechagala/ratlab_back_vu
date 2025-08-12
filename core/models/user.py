from django.contrib.auth.models import AbstractUser
from django.db import models
from django.conf import settings  #  ️ Nuevo import

class User(AbstractUser):
    """Usuario personalizado para autenticación"""
    institution = models.CharField(max_length=100, blank=True)
    department = models.CharField(max_length=100, blank=True)
    
    class Meta:
        app_label = 'core'  #  ️¡Clave para resolver el error!
        verbose_name = "Usuario"
        verbose_name_plural = "Usuarios"
        ordering = ['username']
        db_table = 'auth_user'  # ️ Opcional: Mantener compatibilidad

    def __str__(self):
        return f"{self.username} ({self.email})"
from django.core.exceptions import ValidationError
import logging
from django.apps import apps

logger = logging.getLogger(__name__)

class ExperimentService:
    def __init__(self, file_storage, video_processor):
        self.storage = file_storage
        self.processor = video_processor

    def create_experiment(self, name, mouse_name, date, video_file):
        """Versión definitiva libre de problemas de importación"""
        try:
            # FORMA GARANTIZADA de obtener el modelo
            ExperimentModel = apps.get_model('core', 'Experiment')
            
            if not all([name, mouse_name, date, video_file]):
                raise ValidationError("Todos los campos son requeridos")
            
            file_path = self.storage.save(video_file)
            
            experiment = ExperimentModel(
                name=name,
                mouse_name=mouse_name,
                date=date,
                video_file=file_path,
                status='UPL'
            )
            experiment.save()  # Usamos save() en lugar de create()
            
            self.processor.process(experiment.id)
            return experiment
            
        except Exception as e:
            logger.error(f"Error creando experimento: {str(e)}", exc_info=True)
            raise
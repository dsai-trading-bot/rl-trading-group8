from time_series.models.ARIMA import ARIMAModel
from time_series.models.Chronos import Chronos
from time_series.models.Naive import NaiveModel
from time_series.models.LSTM import LSTMModel


class ModelFactory:

    """
    Factory class for creating model instances based on a model name.

    This class serves as a centralized location for instantiating models using their names and optional parameters.
    By bundling model imports and construction logic in a single place,
    the project remains organized, extensible, and highly configurable.

    Examples:
      >>> model = ModelFactory.create("naive", {"target_col": "close"})
      >>> type(model) <class
      >>> 'time_series.models.baseline.Naive.NaiveModel'>

    Extension:
    To add a new model, simply extend the create method:

    elif model_name == "random_forest":
    ... return RandomForestModel(**params)

    Raises:
        ValueError If an unknown model name is provided.

    """

    @staticmethod
    def create(model_name: str, params: dict):
        """ Creates and returns a model instance based on the model name.

    Parameters:
    model_name : str
        Name of the model, e.g., "naive".
    params : dict
        Parameters to be passed to the respective model constructor.
        Can also be an empty dictionary.

    Returns:
        BaseModel An instance of a concrete model that inherits from BaseModel.

    Raises:
    ValueError If model_name does not match any known model.

    """
        if model_name == "naive":
            return NaiveModel(**params)


        elif model_name == "arima":
            return ARIMAModel(**params)
        elif model_name == "lstm":
            return LSTMModel(**params)
        elif model_name == "chronos": 
            return Chronos(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        

from time_series.feature.transformers import NextCloseFeatureTransformer


  
class FeatureBuilderFactory:
    """
    Factory class for creating feature transformers based on a name.

    This class serves as a centralized instantiation point for all available FeatureTransformers.
    This allows configuration files to simply specify the name of the desired feature builder,
    eliminating the need for complex import or if-logic elsewhere in the code.

    Examples:
    fb = FeatureBuilderFactory.create("next_close",
        target_col="target") type(fb) <class
        'time_series.data.features.NextClose.NextCloseFeatureTransformer'>

    Extension:
        To add a new FeatureBuilder, extend the create method:

        elif feature_builder_name == "rsi": ... return RSIFeatureTransformer(target_col=target_col)

    Raises:
        ValueError If an unknown feature builder name is provided. """

    @staticmethod
    def create(feature_builder_name: str, target_col: str):
        """
        Creates a feature transformer based on the specified name.

        Parameters:
            feature_builder_name : str Name of the desired feature builder. Examples: "next_close".

            target_col : str Name of the column where the generated target variable should be stored.

        Returns:
            FeatureTransformer A concrete feature transformer that inherits from FeatureTransformer.

        Raises:
            ValueError If feature_builder_name does not match any registered FeatureBuilder.

        """
        if feature_builder_name == "next-close":
            return NextCloseFeatureTransformer(target_col=target_col)

        else:
            raise ValueError(f"Unknown Feature Builder '{feature_builder_name}'")
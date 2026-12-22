"""What KinOpt reads: named times, declared value types, canonical ids, a ptmweave network and an optional prior.

`prepare_inputs` turns the user's files into the two tables the model is built from. Nothing about the data is
assumed: the time unit and the value type are declared, ids come from ``ptmweave map``, and everything that is not
used (unresolved entities, phosphatase edges, sites without data) is listed with its reason.
"""
from kinopt.inputs.ids import InputError, read_ids, site_id
from kinopt.inputs.network import NETWORK_FORMAT, Network, read_network
from kinopt.inputs.prepare import (KINASE_DATA_FALLBACKS, PreparedInputs, prepare_inputs, read_series,
                                   resolve_kinase_data_fallback)
from kinopt.inputs.prior import AlphaPrior, read_alpha_prior
from kinopt.inputs.study import Study, read_study, write_study_inputs
from kinopt.inputs.values import VALUE_TYPES, to_linear_fc, value_type_name

__all__ = ["InputError", "read_ids", "site_id", "NETWORK_FORMAT", "Network", "read_network", "PreparedInputs",
           "KINASE_DATA_FALLBACKS", "prepare_inputs", "read_series", "resolve_kinase_data_fallback", "AlphaPrior", "read_alpha_prior", "Study", "read_study", "write_study_inputs", "VALUE_TYPES", "to_linear_fc",
           "value_type_name"]

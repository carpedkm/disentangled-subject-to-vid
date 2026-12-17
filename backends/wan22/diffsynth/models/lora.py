"""
Minimal LoRA implementation for WAN models only.
"""
import torch
from .wan_video_dit import WanModel


class LoRAFromCivitai:
    def __init__(self):
        self.supported_model_classes = []
        self.state_dict_converter = None


    def get_model_wise_lora(self, lora_state_dict, model_resource="peft"):
        # Group LoRA parameters by prefix
        state_dict_groupped = {}
        for name in lora_state_dict:
            prefix_name = ".".join(name.split(".")[:1])
            if prefix_name not in state_dict_groupped:
                state_dict_groupped[prefix_name] = {}
            state_dict_groupped[prefix_name][name] = lora_state_dict[name]

        # Find the target state dict
        state_dict_matched = {}
        for prefix_name in state_dict_groupped:
            if prefix_name in ["unet", "transformer"]:
                state_dict_matched["unet"] = state_dict_groupped[prefix_name]
            elif prefix_name in ["te", "te1", "text_encoder", "text_encoder_1"]:
                state_dict_matched["text_encoder"] = state_dict_groupped[prefix_name]
            elif prefix_name in ["te2", "text_encoder_2", "text_encoder.2"]:
                state_dict_matched["text_encoder_2"] = state_dict_groupped[prefix_name]
            elif prefix_name in ["lora_unet", "lora_te", "lora_te1", "lora_te2"]:
                for name, param in state_dict_groupped[prefix_name].items():
                    names = name.split(".")
                    names[0] = names[0].replace("lora_", "")
                    for i in range(len(names)):
                        if names[i] == "lora_linear_layer":
                            names[i] = names[i + 1]
                            names.pop(i + 1)
                            break
                    name = ".".join(names)
                    if names[0] == "unet":
                        if "unet" not in state_dict_matched:
                            state_dict_matched["unet"] = {}
                        state_dict_matched["unet"][name] = param
                    elif names[0] == "te":
                        if "text_encoder" not in state_dict_matched:
                            state_dict_matched["text_encoder"] = {}
                        state_dict_matched["text_encoder"][name] = param
                    else:
                        if names[0] not in state_dict_matched:
                            state_dict_matched[names[0]] = {}
                        state_dict_matched[names[0]][name] = param
            elif prefix_name == "diffusion_model":
                state_dict_matched["diffusion_model"] = state_dict_groupped[prefix_name]
        return state_dict_matched


    def get_name_dict(self, lora_state_dict, model_resource="peft"):
        # Get model converter
        if self.state_dict_converter is not None:
            state_dict_converter = self.state_dict_converter
        else:
            state_dict_converter = lambda state_dict, **kwargs: state_dict
        # Process peft format LoRA
        lora_name_dict = {}
        for key in lora_state_dict:
            if ".lora" not in key:
                continue
            if model_resource == "diffusers":
                if "lora_linear_layer" in key:
                    continue
                parent_key = key[:key.rfind(".")]
                lora_name = key[key.rfind(".") + 1:]
                if "to_" in lora_name:
                    child_key = lora_name[:lora_name.index(".lora")]
                elif "lora_A" in lora_name or "lora_B" in lora_name:
                    child_key = key[key.rfind(".to_"):]
                    child_key = child_key[child_key.index("to_") + 3: child_key.index(".lora")]
                else:
                    child_key = lora_name[:lora_name.index(".lora")]
                weight_key = parent_key + "." + child_key + ".weight"
                lora_A = key.replace("lora_B", "lora_A").replace("lora.down", "lora_A").replace("lora.up", "lora_B")
                lora_B = key.replace("lora_A", "lora_B").replace("lora.down", "lora_A").replace("lora.up", "lora_B")
            else:
                weight_key = key[:key.rfind(".lora")]
                if model_resource == "civitai":
                    weight_key = weight_key.replace(".processor", "")
                lora_A = key.replace("lora_B", "lora_A").replace("lora.down", "lora_A").replace("lora.up", "lora_B")
                lora_B = key.replace("lora_A", "lora_B").replace("lora.down", "lora_A").replace("lora.up", "lora_B")
                weight_key = weight_key.replace("diffusion_model.", "").replace("diffusion.", "").replace("_lora", "").replace("lora_unet_", "").replace("lora_te_", "").replace("text_encoder_", "").replace("text_encoder.", "").replace("unet.", "").replace("unet_", "").replace("te.", "").replace("te1.", "")
                if weight_key not in ["weight", "bias"]:
                    weight_key = weight_key + ".weight"
            lora_name_dict[weight_key] = (lora_A, lora_B)
        # Apply converter
        lora_name_dict_aligned = {}
        for key, value in lora_name_dict.items():
            key = state_dict_converter({"_".join(key.split(".")): ""}, model_resource=model_resource)
            key = list(key.keys())[0][:-1]
            key = ".".join(key.split("_"))
            lora_name_dict_aligned[key] = value
        return lora_name_dict_aligned


    def match(self, model, lora_state_dict):
        for model_class in self.supported_model_classes:
            if isinstance(model, model_class):
                state_dict_groupped = self.get_model_wise_lora(lora_state_dict)
                if "unet" in state_dict_groupped:
                    return "unet", "peft"
                if "diffusion_model" in state_dict_groupped:
                    return "diffusion_model", "peft"
                if "transformer" in state_dict_groupped:
                    return "transformer", "peft"
                return "", "diffusers"
        return None


    def load(self, model, lora_state_dict, lora_prefix="", alpha=1.0, model_resource="diffusers"):
        # Process LoRA state dict
        state_dict_without_prefix = {name.replace(lora_prefix + ".", ""): param for name, param in lora_state_dict.items() if name.startswith(lora_prefix + ".")}
        lora_name_dict = self.get_name_dict(state_dict_without_prefix, model_resource=model_resource)
        # Apply
        model.load_state_dict_from_lora(state_dict_without_prefix, lora_name_dict, alpha=alpha, device=model.device, dtype=model.dtype)



class GeneralLoRAFromPeft:
    def __init__(self):
        self.supported_model_classes = [WanModel]


    def get_name_dict(self, lora_state_dict):
        lora_name_dict = {}
        for key in lora_state_dict:
            if ".lora_B." not in key:
                continue
            keys = key.split(".")
            if len(keys) > keys.index("lora_B") + 2:
                keys.pop(keys.index("lora_B") + 1)
            keys.pop(keys.index("lora_B"))
            if keys[0] == "diffusion_model":
                keys.pop(0)
            keys.pop(-1)
            target_name = ".".join(keys)
            lora_name_dict[target_name] = (key, key.replace(".lora_B.", ".lora_A."))
        return lora_name_dict


    def match(self, model, lora_state_dict):
        for model_class in self.supported_model_classes:
            if isinstance(model, model_class):
                return "", "peft"
        return None


    def load(self, model, lora_state_dict, lora_prefix="", alpha=1.0, model_resource="peft"):
        updated_num = 0
        lora_name_dict = self.get_name_dict(lora_state_dict)
        for name, module in model.named_modules():
            if name in lora_name_dict:
                weight_up = lora_state_dict[lora_name_dict[name][0]].to(device=model.device, dtype=model.dtype)
                weight_down = lora_state_dict[lora_name_dict[name][1]].to(device=model.device, dtype=model.dtype)
                if len(weight_up.shape) == 4:
                    weight_up = weight_up.squeeze(3).squeeze(2)
                    weight_down = weight_down.squeeze(3).squeeze(2)
                    weight_lora = alpha * torch.mm(weight_up, weight_down).unsqueeze(2).unsqueeze(3)
                else:
                    weight_lora = alpha * torch.mm(weight_up, weight_down)
                if hasattr(module, "weight"):
                    if isinstance(module.weight, torch.nn.Parameter):
                        module.weight.data += weight_lora
                    else:
                        module.weight += weight_lora
                else:
                    linear_layer = module
                    linear_layer.weight.data += weight_lora
                updated_num += 1
        print(f"{updated_num} tensors are updated by LoRA.")



class WanLoRAConverter:
    def __init__(self):
        pass

    @staticmethod
    def align_to_opensource_format(state_dict, **kwargs):
        state_dict = {"diffusion_model." + name.replace(".default.", "."): param for name, param in state_dict.items()}
        return state_dict

    @staticmethod
    def align_to_diffsynth_format(state_dict, **kwargs):
        state_dict = {name.replace("diffusion_model.", "").replace(".", ".default."): param for name, param in state_dict.items()}
        return state_dict



def get_lora_loaders():
    """Returns only the LoRA loaders needed for WAN models."""
    return [GeneralLoRAFromPeft()]

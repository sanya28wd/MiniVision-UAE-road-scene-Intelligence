from dataclasses import dataclass, field
import json


@dataclass
class MiniVisionConfig:
	vision_model_name: str = "facebook/deit-tiny-patch16-224"
	text_model_name: str = "google/flan-t5-small"
	device: str = "cpu"
	freeze_backbones: bool = True
	fusion_hidden_dim: int = 256
	max_text_len: int = 32
	caption_prefix: str = "MiniVision sees"
	caption_vocab: list[str] = field(
		default_factory=lambda: [
			# Highway & Road Scenes
			"a car on a highway",
			"a vehicle on E311 highway",
			"a highway with direction signs",
			"a road leading towards Abu Dhabi",
			"a highway towards Sharjah",
			"a vehicle on a major road",
			"a highway with multiple lanes",
			"a road with traffic",
			"a highway intersection",
			"a road with a billboard",

			# Specific UAE Highways
			"a car on E311 towards Abu Dhabi",
			"a vehicle heading to Ras Al Khor",
			"a highway in the Al Nahda area",
			"a vehicle near Al Khan area",
			"a road towards Sharjah",
			"a highway approaching Dubai Mall area",
			"a vehicle on Sheikh Zayed Road",
			"a car on Emirates Road",

			# Traffic & Signals
			"a car at a traffic signal",
			"a vehicle near traffic lights",
			"a car waiting at a red light",
			"a vehicle at an intersection",
			"traffic on a busy road",
			"cars on a congested highway",

			# License Plates & Details
			"a car with visible license plate",
			"a vehicle from Dubai",
			"a registered vehicle",
			"a car with plate number visible",
			"multiple vehicles on road",

			# Landmarks & Destinations
			"Burj Khalifa visible in skyline",
			"Dubai skyline view",
			"urban Dubai scene",
			"a vehicle near Burj Khalifa",
			"a car in Dubai city",
			"a scene from Dubai at night",
			"Dubai Mall area",
			"a parking lot scene",

			# Speed & Limitations
			"a highway with speed limit sign",
			"a road with 120 km/h limit",
			"a vehicle on a speed-limited road",
			"a highway with regulatory signs",

			# General Road Scenes
			"a car driving on a paved road",
			"a vehicle on an empty highway",
			"a road during daytime",
			"a scene from inside a vehicle",
			"view from driver's perspective",
			"a moving vehicle on road",
			"a stationary car",
			"a parked vehicle",

			# Night & Evening
			"a night time road scene",
			"a highway at evening",
			"a road with street lights",
			"urban night scene",
			"a vehicle on illuminated road",

			# Weather & Conditions
			"a clear day on highway",
			"a sunny road scene",
			"a highway in good weather",
			"a road with clear visibility",

			# Directional Signs
			"directional signboard visible",
			"road sign showing directions",
			"highway sign indicating route",
			"exit sign on highway",
			"destination sign visible",

			# Multi-vehicle
			"multiple vehicles on highway",
			"traffic flow on road",
			"convoy of vehicles",
			"vehicles in traffic jam",
			"cars moving on highway",

			# Specific Locations (UAE)
			"a vehicle on Dubai road",
			"a car in Abu Dhabi direction",
			"Sharjah bound traffic",
			"a highway in UAE",
			"an Emirati road scene",
			"a vehicle on gulf highway",

			# City & Urban
			"a car in urban area",
			"city traffic scene",
			"downtown area",
			"urban street view",
			"a road in city center",

			# Generic Fallbacks
			"a scene",
			"a vehicle",
			"a road",
			"a car",
			"a highway",
			"a street",
			"a landmark",
		]
	)
	vqa_labels: list[str] = field(
		default_factory=lambda: [
			"yes",
			"no",
			"unclear",
			"likely one object",
			"likely multiple objects",
			"cannot infer from this image",
		]
	)


def load_config(_config_path: str | None = None) -> MiniVisionConfig:
	config = MiniVisionConfig()
	if not _config_path:
		return config

	with open(_config_path, "r", encoding="utf-8") as f:
		data = json.load(f)

	# Only apply keys already declared in the dataclass.
	valid_keys = set(config.__dataclass_fields__.keys())
	for key, value in data.items():
		if key in valid_keys:
			setattr(config, key, value)
	return config



"""Host-only simulation configuration, independent of products and time grids."""

from dataclasses import dataclass
from os import PathLike

from openxva._json import read_section, require_keys


@dataclass(frozen=True)
class SimulationConfig:
    """Path count and unsigned 32-bit seed; no curve, product, or time grid."""

    n_paths: int
    seed: int

    def __post_init__(self) -> None:
        if type(self.n_paths) is not int or self.n_paths < 1:
            raise ValueError("n_paths must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")

    @classmethod
    def from_json(cls, path: str | PathLike[str]) -> "SimulationConfig":
        """Read and validate only the simulation section."""
        section = read_section(path, "simulation")
        require_keys(section, {"n_paths", "seed"}, "simulation")
        return cls(**section)

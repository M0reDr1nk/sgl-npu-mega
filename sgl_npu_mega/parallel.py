"""Process coordinates for EP/TP MegaKernel model paths."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelTopology:
    ep_size: int
    tp_size: int
    world_rank: int

    def __post_init__(self) -> None:
        if self.ep_size < 1 or self.tp_size < 1:
            raise ValueError("ep_size and tp_size must be positive")
        if not 0 <= self.world_rank < self.world_size:
            raise ValueError(
                f"world_rank={self.world_rank} is outside [0, {self.world_size})"
            )
        if self.ep_size > 1 and self.tp_size > 1:
            raise NotImplementedError(
                "EP and TP subgroups are not implemented; use EP×TP1 or EP1×TP"
            )

    @property
    def world_size(self) -> int:
        return self.ep_size * self.tp_size

    @property
    def ep_rank(self) -> int:
        return self.world_rank // self.tp_size

    @property
    def tp_rank(self) -> int:
        return self.world_rank % self.tp_size

    @classmethod
    def from_coords(
        cls, *, ep_size: int, ep_rank: int, tp_size: int, tp_rank: int
    ) -> "ParallelTopology":
        if not 0 <= ep_rank < ep_size or not 0 <= tp_rank < tp_size:
            raise ValueError("ep_rank or tp_rank is outside its group")
        return cls(
            ep_size=ep_size,
            tp_size=tp_size,
            world_rank=ep_rank * tp_size + tp_rank,
        )


@dataclass(frozen=True)
class ExpertPartition:
    """Contiguous global expert range owned by one EP rank."""

    num_experts: int
    ep_size: int
    ep_rank: int

    def __post_init__(self) -> None:
        if self.num_experts < 1 or self.ep_size < 1:
            raise ValueError("num_experts and ep_size must be positive")
        if self.num_experts % self.ep_size:
            raise ValueError("num_experts must be divisible by ep_size")
        if not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("ep_rank is outside the EP group")

    @property
    def local_count(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def start(self) -> int:
        return self.ep_rank * self.local_count

    @property
    def stop(self) -> int:
        return self.start + self.local_count

    def owns(self, global_expert_id: int) -> bool:
        return self.start <= global_expert_id < self.stop

    def local_id(self, global_expert_id: int) -> int:
        if not self.owns(global_expert_id):
            raise ValueError(
                f"global expert {global_expert_id} is not owned by EP rank {self.ep_rank}"
            )
        return global_expert_id - self.start

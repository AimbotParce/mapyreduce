import asyncio
from collections import defaultdict
from typing import (
    Awaitable,
    Callable,
    DefaultDict,
    Iterable,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    overload,
)

KIM = TypeVar("KIM", contravariant=True)
VIM = TypeVar("VIM", contravariant=True)
KOM = TypeVar("KOM", covariant=True)
VOM = TypeVar("VOM", covariant=True)

KIC = TypeVar("KIC", contravariant=True)
VIC = TypeVar("VIC")
KOC = TypeVar("KOC", covariant=True)
VOC = TypeVar("VOC", covariant=True)

KIR = TypeVar("KIR", contravariant=True)
VIR = TypeVar("VIR")
KOR = TypeVar("KOR", covariant=True)
VOR = TypeVar("VOR", covariant=True)


class Mapper(Protocol[KIM, VIM, KOM, VOM]):
    async def __call__(self, key: KIM, value: VIM, /, emit: Callable[[KOM, VOM], Awaitable[None]]) -> None: ...


class Combiner(Protocol[KIC, VIC, KOC, VOC]):
    async def __call__(self, key: KIC, values: List[VIC], /, emit: Callable[[KOC, VOC], Awaitable[None]]) -> None: ...


class Reducer(Protocol[KIR, VIR, KOR, VOR]):
    async def __call__(self, key: KIR, values: List[VIR], /, emit: Callable[[KOR, VOR], Awaitable[None]]) -> None: ...


K0 = TypeVar("K0")
V0 = TypeVar("V0")
K1 = TypeVar("K1")
V1 = TypeVar("V1")
K2 = TypeVar("K2")
V2 = TypeVar("V2")
KR = TypeVar("KR")
VR = TypeVar("VR")


class MapReduceEngine(object):
    def __init__(self, num_workers: int = 1) -> None:
        """
        Initializes the MapReduce engine.
        Args:
            num_workers: The number of worker tasks to use for processing.
        """
        self.num_workers = num_workers

    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        mapper: Mapper[K0, V0, K1, V1],
        combiner: Combiner[K1, V1, K2, V2],
        reducer: Reducer[K2, V2, KR, VR],
    ) -> List[Tuple[KR, VR]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        combiner: Combiner[K0, V0, K1, V1],
        reducer: Reducer[K1, V1, KR, VR],
    ) -> List[Tuple[KR, VR]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        mapper: Mapper[K0, V0, K1, V1],
        reducer: Reducer[K1, V1, KR, VR],
    ) -> List[Tuple[KR, VR]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        mapper: Mapper[K0, V0, K1, V1],
        combiner: Combiner[K1, V1, KR, VR],
    ) -> List[Tuple[KR, List[VR]]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        mapper: Mapper[K0, V0, K1, V1],
    ) -> List[Tuple[K1, List[V1]]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        combiner: Combiner[K0, V0, K1, V1],
    ) -> List[Tuple[K1, List[V1]]]: ...
    @overload
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        reducer: Reducer[K0, V0, KR, VR],
    ) -> List[Tuple[KR, VR]]: ...
    async def run(
        self,
        input_data: Iterable[Tuple[K0, V0]],
        *,
        mapper: Optional[Mapper[K0, V0, K1, V1]] = None,
        combiner: Optional[Combiner[K1, V1, K2, V2]] = None,
        reducer: Optional[Reducer[K2, V2, KR, VR]] = None,
    ):
        """
        Runs the MapReduce job asynchronously.
        Args:
            input_data: An iterable of key-value pairs to process.
            mapper: An asynchronous mapper function. If None, shuffling happens
                directly from input to reducer.
            combiner: An asynchronous combiner function. If None, no combining
                is performed.
            reducer: An asynchronous reducer function. If None, returns the
                mapped and shuffled data directly.
        Returns:
            A list of key-value pairs resulting from the MapReduce job.
        """

        # Map phase
        intermediate: List[List[Tuple[K1, V1]]] = [[] for _ in range(self.num_workers)]

        tasks = []
        for j, (key, value) in enumerate(input_data):
            if mapper is not None:

                async def mapper_emit(k: K1, v: V1) -> None:
                    intermediate[j % self.num_workers].append((k, v))

                tasks.append(mapper(key, value, mapper_emit))
            if mapper is None:
                intermediate[j % self.num_workers].append((key, value))  # type: ignore
        if mapper is not None:
            await asyncio.gather(*tasks)

        # Prepare for combine phase (pre-shuffle)
        combiner_shuffled: List[List[Tuple[K1, List[V1]]]] = []
        for part in intermediate:
            # Group by key (local shuffles before combining)
            this_mapper_shuffled: DefaultDict[K1, List[V1]] = defaultdict(list)
            for key, value in part:
                this_mapper_shuffled[key].append(value)
            combiner_shuffled.append([(key, values) for key, values in this_mapper_shuffled.items()])

        # Combine phase
        if combiner is not None:
            combined: List[List[Tuple[K2, V2]]] = [[] for _ in range(self.num_workers)]
            tasks = []
            for part in combiner_shuffled:
                for key, values in part:

                    async def combiner_emit(k: K2, v: V2) -> None:
                        combined[j % self.num_workers].append((k, v))

                    tasks.append(combiner(key, values, combiner_emit))
            await asyncio.gather(*tasks)
        else:
            combined = intermediate  # type: ignore

        # Flatten combined results
        flat_combined: List[Tuple[K2, V2]] = []
        for part in combined:
            flat_combined.extend(part)

        # Shuffle phase
        reducer_shuffled: DefaultDict[K2, List[V2]] = defaultdict(list)
        for key, value in flat_combined:
            reducer_shuffled[key].append(value)

        if reducer is not None:
            # Reduce phase
            tasks = []
            output: List[Tuple[KR, VR]] = []
            for key, values in reducer_shuffled.items():

                async def reducer_emit(k: KR, v: VR) -> None:
                    output.append((k, v))

                tasks.append(reducer(key, values, reducer_emit))
            await asyncio.gather(*tasks)
        else:
            output = list(reducer_shuffled.items())  # type: ignore

        return output

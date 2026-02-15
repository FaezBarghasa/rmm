# RMM: Redox Memory Manager

The Redox Memory Manager (RMM) is the low-level library that handles physical and virtual memory management. It is a critical component used by the kernel to manage the machine's RAM and address spaces.

## Core Responsibilities

- **Physical Page Allocation**: Managing the bitmap or list of free physical RAM pages.
- **Virtual Memory Mapping**: Creating and modifying page tables (x86_64, AArch64, RISC-V).
- **Architecture Abstraction**: Providing a unified interface for paging regardless of the underlying CPU architecture.

## Design

RMM is designed to be:

- **Zero-Allocation**: It cannot rely on a heap, as it is the component that *provides* the foundation for a heap.
- **Fast**: High-performance mapping and unmapping operations.
- **Safe**: Leveraging Rust's safety features to prevent incorrect memory configurations.

## Platform Support

RMM includes specialized implementations for:

- **x86_64**: 4-level (PML4) and 5-level page tables.
- **AArch64**: Standard ARMv8 paging.
- **RISC-V 64**: Sv39 and Sv48 paging.

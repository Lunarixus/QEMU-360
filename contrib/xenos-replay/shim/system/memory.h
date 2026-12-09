/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef XR_MEMORY_H
#define XR_MEMORY_H
typedef struct AddressSpace { int unused; } AddressSpace;
extern AddressSpace address_space_memory;
uint32_t ldl_le_phys(AddressSpace *as, uint64_t addr);
uint32_t ldl_be_phys(AddressSpace *as, uint64_t addr);
void stl_le_phys(AddressSpace *as, uint64_t addr, uint32_t v);
#endif

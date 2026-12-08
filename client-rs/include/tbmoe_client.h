#ifndef TBMOE_CLIENT_H
#define TBMOE_CLIENT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TbClient TbClient;
typedef struct TbPagedBank TbPagedBank;

enum {
    TBMOE_OK = 0,
    TBMOE_LOCAL_ERROR = -1,
    TBMOE_INVALID_INPUT = -2,
    TBMOE_BAD_REQUEST = 1,
    TBMOE_NOT_FOUND = 2,
    TBMOE_OUT_OF_RANGE = 3,
    TBMOE_REMOTE_IO = 4,
    TBMOE_CHECKSUM = 5,
    TBMOE_QUEUE_FULL = 6,
    TBMOE_BUFFER_TOO_SMALL = 7
};

enum { TBMOE_LRU = 0, TBMOE_LFU = 1, TBMOE_SLRU = 2 };

typedef struct {
    uint8_t *data;
    size_t len;
} TbBuffer;

typedef struct {
    uint16_t proj;
    uint8_t kind;
    uint8_t dtype;
} TbField;

typedef struct {
    uint8_t kind;
    uint8_t dtype;
    uint32_t row_bytes;
} TbComponent;

typedef struct {
    uint32_t key;
    uint64_t offset;
    uint64_t len;
} TbSlabRange;

typedef struct {
    TbField field;
    uint8_t *data;
    size_t len;
    size_t stride;
    size_t nbytes;
} TbSlotField;

typedef struct {
    uint64_t bytes_served, expert_reqs, engram_reqs, prefetch_reqs, avg_pread_us;
} TbServerStats;

typedef struct {
    uint64_t bytes_fetched, fetched_experts, fetch_ns_total, fetch_calls;
    uint64_t p50_fetch_ns, p99_fetch_ns, p50_engram_ns, p99_engram_ns, engram_bytes_fetched;
} TbTransferStats;

typedef struct {
    uint64_t bytes_fetched, fetched_experts, fetch_ns_total, fetch_calls;
    uint64_t p50_fetch_ns, p99_fetch_ns, p50_engram_ns, p99_engram_ns, engram_bytes_fetched;
    uint64_t nvme_hits, nvme_misses, nvme_bytes_read, nvme_bytes_written, nvme_evictions, nvme_used_bytes;
} TbTransferStatsEx;

typedef struct {
    uint64_t hits, misses, evictions, bytes_fetched, fetch_ns_total, fetch_calls;
    uint64_t prefetch_enqueued, nvme_hits, p50_fetch_ns, p99_fetch_ns;
} TbBankStats;

/*
 * Keep handles and all supplied spans live until return. Input spans must be
 * readable and output spans exclusively writable while used. Zero-length
 * spans may use NULL. Destroy a handle once, after all calls have returned.
 * An unsuccessful scatter may have overwritten part of its destinations.
 */
TbClient *tb_client_create(const uint8_t *endpoint, size_t endpoint_len,
                           uint32_t streams, uint32_t timeout_ms, uint8_t verify_blake3);
void tb_client_destroy(TbClient *client);

/* Same-thread diagnostic for the last local or remote failure, including creation.
 * Returns required text bytes before the NUL terminator. client may be NULL. */
size_t tb_client_last_error(const TbClient *client, uint8_t *out, size_t cap);

/* With cap=0, out_len receives the required JSON byte count. JSON has no NUL suffix. */
int32_t tb_client_hello_json(const TbClient *client, uint8_t *out, size_t cap, size_t *out_len);
int32_t tb_client_hello_json_ex(const TbClient *client, uint8_t *out, size_t cap,
                              size_t *out_len, uint32_t client_flags, uint8_t refresh);

/* Supply every selected field in (projection, kind) order and destinations in
 * expert-ID order, with field order within each expert. */
int32_t tb_client_get_experts_scatter(const TbClient *client, uint16_t layer, uint16_t proj_mask,
                                    const uint32_t *ids, size_t count, const TbField *fields,
                                    size_t field_count, const TbBuffer *dest, size_t dest_count);
int32_t tb_client_get_engram_scatter(const TbClient *client, uint16_t table, uint16_t comp_mask,
                                   const uint64_t *rows, size_t count, uint8_t dedupe,
                                   const TbComponent *components, const TbBuffer *dest,
                                   size_t comp_count);
int32_t tb_client_get_slabs_scatter(const TbClient *client, const TbSlabRange *ranges,
                                  const TbBuffer *dest, size_t count);

int32_t tb_client_prefetch_async(const TbClient *client, uint8_t target_kind, uint16_t target,
                                const uint64_t *ids, size_t count);
int32_t tb_client_prefetch_ack(const TbClient *client, uint8_t target_kind, uint16_t target,
                             const uint64_t *ids, size_t count);
int32_t tb_client_ping_stats(const TbClient *client, TbServerStats *out);
int32_t tb_client_transfer_stats(const TbClient *client, TbTransferStats *out);
int32_t tb_client_transfer_stats_ex(const TbClient *client, TbTransferStatsEx *out);
/* Limits apply to the active checkpoint directory. Pass dir_len=0 to disable. */
int32_t tb_client_set_nvme_cache(const TbClient *client, const uint8_t *dir, size_t dir_len,
                                 uint64_t max_bytes, uint64_t max_entry_bytes);
/* Wait for previously queued writes. Destroy also drains the writer. */
int32_t tb_client_flush_nvme(const TbClient *client);

TbPagedBank *tb_paged_bank_create(uint32_t num_layers, uint32_t num_experts,
                                 uint32_t k_slots, uint32_t policy);
TbPagedBank *tb_paged_bank_create_layout(const uint32_t *experts_per_layer, size_t num_layers,
                                        uint32_t k_slots, uint32_t policy);
void tb_paged_bank_destroy(TbPagedBank *bank);

/* The cache directory must be scoped to the immutable checkpoint. Pass len=0 to disable. */
int32_t tb_paged_bank_set_nvme_cache(const TbPagedBank *bank, const uint8_t *path, size_t len);
/* Wait for previously queued writes. Destroy also drains the writer. */
int32_t tb_paged_bank_flush_nvme(const TbPagedBank *bank);

/* Returns 0 with one pin per output slot, or 8 if any expert needs paging. */
int32_t tb_paged_bank_try_pin_hits(const TbPagedBank *bank, uint16_t layer,
                                  const uint32_t *ids, size_t count, uint32_t *out_slots);

/*
 * Every output ID array has capacity count. Each occurrence in out_slots owns
 * one pin. Commit all filled reservations before releasing the corresponding pins.
 * Rollback invalidates the named reservations and releases their pins, leaving
 * the caller responsible for releasing the pins on the hits.
 */
int32_t tb_paged_bank_plan_and_pin(const TbPagedBank *bank, uint16_t layer,
                                 const uint32_t *ids, size_t count, uint32_t *out_slots,
                                 uint32_t *out_miss_experts, uint32_t *out_miss_slots,
                                 size_t *out_miss_count);
int32_t tb_paged_bank_commit_misses(const TbPagedBank *bank, uint16_t layer,
                                  const uint32_t *miss_experts, const uint32_t *miss_slots,
                                  size_t miss_count);
int32_t tb_paged_bank_rollback_misses(const TbPagedBank *bank, uint16_t layer,
                                    const uint32_t *miss_slots, size_t miss_count);
int32_t tb_paged_bank_unpin(const TbPagedBank *bank, uint16_t layer,
                          const uint32_t *slot_ids, size_t count);
int32_t tb_paged_bank_stats(const TbPagedBank *bank, TbBankStats *out);
int32_t tb_paged_bank_prefetch_async(const TbPagedBank *bank, const TbClient *client,
                                   uint16_t wire_layer, const uint64_t *ids, size_t count);
int32_t tb_paged_bank_prefetch_layer_async(const TbPagedBank *bank, const TbClient *client,
                                         uint16_t bank_layer, uint16_t wire_layer,
                                         const uint64_t *ids, size_t count);

/*
 * Scatter into reservations from plan_and_pin after the caller has finished
 * reading the victim slots. On failure reservations and pins remain owned by
 * the caller, which must roll back misses and unpin hits.
 */
int32_t tb_paged_bank_fetch_and_commit(const TbPagedBank *bank, const TbClient *client,
                                     uint16_t bank_layer, uint16_t wire_layer,
                                     const uint32_t *miss_experts, const uint32_t *miss_slots,
                                     size_t miss_count, const TbSlotField *fields,
                                     size_t field_count);

/*
 * Fields and their buffers are fixed for the lifetime of the bank and ordered
 * as in GET_EXPERTS. bank_layer is the dense page-table index, while wire_layer
 * identifies the layer in HELLO. Call unpin with every returned slot occurrence
 * after the consumer finishes reading. On failure every pin from this call is
 * released and overwritten victims are invalidated.
 */
int32_t tb_paged_ensure_and_fetch(const TbPagedBank *bank, const TbClient *client,
                                uint16_t bank_layer, uint16_t wire_layer, const uint32_t *ids,
                                size_t count, const TbSlotField *fields, size_t field_count,
                                uint32_t *out_slots);

#ifdef __cplusplus
}
#endif
#endif

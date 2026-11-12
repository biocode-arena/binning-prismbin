#pragma once
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <omp.h>

namespace prismbin {

// Self-contained, bounds-safe, table-driven RFC 1951 raw Deflate decompressor
// tailored for BGZF blocks (max 65536 uncompressed bytes).
class RawInflater {
public:
    static constexpr int FAST_BITS = 10;
    static constexpr int FAST_MASK = (1 << FAST_BITS) - 1;

    struct HuffTable {
        // Entry: bits 0..11 = symbol, bits 12..15 = code_len (0 = invalid / subtable needed)
        // For codes > FAST_BITS, we fall back to canonical decode.
        uint16_t fast[1 << FAST_BITS];
        uint16_t counts[16];
        uint16_t symbols[320];
        int max_len = 0;

        bool build(const uint8_t* lengths, int num_syms) {
            std::memset(counts, 0, sizeof(counts));
            max_len = 0;
            for (int i = 0; i < num_syms; ++i) {
                uint8_t l = lengths[i];
                if (l > 15) return false;
                if (l > 0) {
                    counts[l]++;
                    if (l > max_len) max_len = l;
                }
            }
            std::memset(fast, 0, sizeof(fast));
            if (max_len == 0) return true;

            // Check oversubscribed tree
            int left = 1;
            for (int l = 1; l <= 15; ++l) {
                left <<= 1;
                left -= counts[l];
                if (left < 0) return false;
            }

            uint16_t offsets[16];
            offsets[1] = 0;
            for (int l = 1; l < 15; ++l) {
                offsets[l + 1] = offsets[l] + counts[l];
            }

            for (int sym = 0; sym < num_syms; ++sym) {
                uint8_t l = lengths[sym];
                if (l > 0) {
                    symbols[offsets[l]++] = static_cast<uint16_t>(sym);
                }
            }

            // Populate fast lookup table for codes with length <= FAST_BITS
            uint32_t code = 0;
            int sym_idx = 0;
            for (int l = 1; l <= max_len; ++l) {
                int cnt = counts[l];
                for (int k = 0; k < cnt; ++k) {
                    uint16_t sym = symbols[sym_idx++];
                    if (l <= FAST_BITS) {
                        uint32_t rev = reverse_bits(code, l);
                        uint16_t entry = static_cast<uint16_t>(sym | (l << 12));
                        uint32_t step = 1u << l;
                        for (uint32_t idx = rev; idx < (1u << FAST_BITS); idx += step) {
                            fast[idx] = entry;
                        }
                    }
                    code++;
                }
                code <<= 1;
            }
            return true;
        }

        static inline uint32_t reverse_bits(uint32_t x, int n) {
            uint32_t r = 0;
            for (int i = 0; i < n; ++i) {
                r = (r << 1) | (x & 1u);
                x >>= 1;
            }
            return r;
        }
    };

    struct BitReader {
        const uint8_t* src;
        size_t len;
        size_t pos = 0;
        uint64_t bitbuf = 0;
        int bitcnt = 0;

        BitReader(const uint8_t* s, size_t l) : src(s), len(l) {}

        inline void refill() {
            while (bitcnt <= 56 && pos < len) {
                bitbuf |= static_cast<uint64_t>(src[pos++]) << bitcnt;
                bitcnt += 8;
            }
        }

        inline bool ensure(int n) {
            if (bitcnt < n) refill();
            return bitcnt >= n;
        }

        inline uint32_t peek(int n) const {
            return static_cast<uint32_t>(bitbuf & ((1ull << n) - 1ull));
        }

        inline void drop(int n) {
            bitbuf >>= n;
            bitcnt -= n;
        }

        inline uint32_t read_bits(int n) {
            if (n == 0) return 0;
            if (bitcnt < n) refill();
            uint32_t val = static_cast<uint32_t>(bitbuf & ((1ull << n) - 1ull));
            bitbuf >>= n;
            bitcnt -= n;
            return val;
        }

        inline void align_byte() {
            int rem = bitcnt & 7;
            bitbuf >>= rem;
            bitcnt -= rem;
        }

        inline int decode(const HuffTable& ht) {
            if (bitcnt < 15) refill();
            uint16_t entry = ht.fast[bitbuf & FAST_MASK];
            if (entry != 0) {
                int l = entry >> 12;
                if (bitcnt < l) return -1;
                bitbuf >>= l;
                bitcnt -= l;
                return entry & 0x0FFFu;
            }
            // Slow path for code length > FAST_BITS (11..15 bits)
            uint32_t code = 0;
            int first = 0;
            int index = 0;
            for (int l = 1; l <= ht.max_len; ++l) {
                if (bitcnt < l) return -1;
                code = (code << 1) | static_cast<uint32_t>((bitbuf >> (l - 1)) & 1ull);
                int count = ht.counts[l];
                if (static_cast<int>(code) - count < first) {
                    int sym = ht.symbols[index + (static_cast<int>(code) - first)];
                    bitbuf >>= l;
                    bitcnt -= l;
                    return sym;
                }
                index += count;
                first = (first + count) << 1;
            }
            return -1;
        }
    };

    static const HuffTable& fixed_lit_table() {
        static HuffTable tbl = []() {
            HuffTable t;
            uint8_t lens[288];
            for (int i = 0; i <= 143; ++i) lens[i] = 8;
            for (int i = 144; i <= 255; ++i) lens[i] = 9;
            for (int i = 256; i <= 279; ++i) lens[i] = 7;
            for (int i = 280; i <= 287; ++i) lens[i] = 8;
            t.build(lens, 288);
            return t;
        }();
        return tbl;
    }

    static const HuffTable& fixed_dist_table() {
        static HuffTable tbl = []() {
            HuffTable t;
            uint8_t lens[32];
            for (int i = 0; i < 32; ++i) lens[i] = 5;
            t.build(lens, 32);
            return t;
        }();
        return tbl;
    }

    static bool inflate(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, size_t& out_len) {
        static constexpr uint16_t LEN_BASE[29] = {
            3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
            35,43,51,59,67,83,99,115,131,163,195,227,258
        };
        static constexpr uint8_t LEN_EXTRA[29] = {
            0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
            3,3,3,3,4,4,4,4,5,5,5,5,0
        };
        static constexpr uint16_t DIST_BASE[30] = {
            1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
            257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
        };
        static constexpr uint8_t DIST_EXTRA[30] = {
            0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
            7,7,8,8,9,9,10,10,11,11,12,12,13,13
        };
        static constexpr uint8_t CL_ORDER[19] = {
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
        };

        BitReader br(src, src_len);
        size_t opos = 0;
        HuffTable dyn_lit, dyn_dist, cl_tbl;

        bool bfinal = false;
        while (!bfinal) {
            if (!br.ensure(3)) return false;
            bfinal = (br.read_bits(1) != 0);
            uint32_t btype = br.read_bits(2);

            if (btype == 0) {
                br.align_byte();
                if (!br.ensure(32)) return false;
                uint16_t len = static_cast<uint16_t>(br.read_bits(16));
                uint16_t nlen = static_cast<uint16_t>(br.read_bits(16));
                if (len != static_cast<uint16_t>(~nlen)) return false;
                if (opos + len > dst_cap) return false;
                // Drain remaining bytes in bitbuf first
                while (len > 0 && br.bitcnt >= 8) {
                    dst[opos++] = static_cast<uint8_t>(br.read_bits(8));
                    len--;
                }
                if (len > 0) {
                    if (br.pos + len > br.len) return false;
                    std::memcpy(dst + opos, br.src + br.pos, len);
                    br.pos += len;
                    opos += len;
                }
            } else if (btype == 1 || btype == 2) {
                const HuffTable* lit_tbl = nullptr;
                const HuffTable* dist_tbl = nullptr;
                if (btype == 1) {
                    lit_tbl = &fixed_lit_table();
                    dist_tbl = &fixed_dist_table();
                } else {
                    if (!br.ensure(14)) return false;
                    int hlit = static_cast<int>(br.read_bits(5)) + 257;
                    int hdist = static_cast<int>(br.read_bits(5)) + 1;
                    int hclen = static_cast<int>(br.read_bits(4)) + 4;
                    if (hlit > 286 || hdist > 30) return false;

                    uint8_t cl_lens[19] = {0};
                    for (int i = 0; i < hclen; ++i) {
                        if (!br.ensure(3)) return false;
                        cl_lens[CL_ORDER[i]] = static_cast<uint8_t>(br.read_bits(3));
                    }
                    if (!cl_tbl.build(cl_lens, 19)) return false;

                    uint8_t lengths[320] = {0};
                    int total_codes = hlit + hdist;
                    int idx = 0;
                    while (idx < total_codes) {
                        int sym = br.decode(cl_tbl);
                        if (sym < 0) return false;
                        if (sym < 16) {
                            lengths[idx++] = static_cast<uint8_t>(sym);
                        } else if (sym == 16) {
                            if (idx == 0 || !br.ensure(2)) return false;
                            int rep = static_cast<int>(br.read_bits(2)) + 3;
                            if (idx + rep > total_codes) return false;
                            uint8_t prev = lengths[idx - 1];
                            for (int r = 0; r < rep; ++r) lengths[idx++] = prev;
                        } else if (sym == 17) {
                            if (!br.ensure(3)) return false;
                            int rep = static_cast<int>(br.read_bits(3)) + 3;
                            if (idx + rep > total_codes) return false;
                            for (int r = 0; r < rep; ++r) lengths[idx++] = 0;
                        } else if (sym == 18) {
                            if (!br.ensure(7)) return false;
                            int rep = static_cast<int>(br.read_bits(7)) + 11;
                            if (idx + rep > total_codes) return false;
                            for (int r = 0; r < rep; ++r) lengths[idx++] = 0;
                        } else {
                            return false;
                        }
                    }
                    if (!dyn_lit.build(lengths, hlit)) return false;
                    if (!dyn_dist.build(lengths + hlit, hdist)) return false;
                    lit_tbl = &dyn_lit;
                    dist_tbl = &dyn_dist;
                }

                while (true) {
                    int sym = br.decode(*lit_tbl);
                    if (sym < 0) return false;
                    if (sym < 256) {
                        if (opos >= dst_cap) return false;
                        dst[opos++] = static_cast<uint8_t>(sym);
                    } else if (sym == 256) {
                        break;
                    } else {
                        int lidx = sym - 257;
                        if (lidx >= 29) return false;
                        int extra_l = LEN_EXTRA[lidx];
                        if (!br.ensure(extra_l)) return false;
                        size_t length = LEN_BASE[lidx] + br.read_bits(extra_l);

                        int dsym = br.decode(*dist_tbl);
                        if (dsym < 0 || dsym >= 30) return false;
                        int extra_d = DIST_EXTRA[dsym];
                        if (!br.ensure(extra_d)) return false;
                        size_t dist = DIST_BASE[dsym] + br.read_bits(extra_d);

                        if (dist > opos || opos + length > dst_cap) return false;
                        uint8_t* out_p = dst + opos;
                        const uint8_t* ref_p = out_p - dist;
                        if (dist >= length) {
                            std::memcpy(out_p, ref_p, length);
                        } else if (dist == 1) {
                            std::memset(out_p, *ref_p, length);
                        } else {
                            for (size_t k = 0; k < length; ++k) {
                                out_p[k] = ref_p[k];
                            }
                        }
                        opos += length;
                    }
                }
            } else {
                return false;
            }
        }
        out_len = opos;
        return true;
    }
};

// Decompress a single BGZF block starting at `buf` (with `avail` bytes available).
// Sets `comp_block_size` and `uncomp_size`.
inline bool decompress_bgzf_block(
    const uint8_t* buf, size_t avail,
    uint8_t* out, size_t out_cap,
    size_t& comp_block_size, size_t& uncomp_size)
{
    if (avail < 28) return false;
    if (buf[0] != 0x1f || buf[1] != 0x8b || buf[2] != 0x08 || (buf[3] & 0x04) == 0) {
        return false;
    }
    uint16_t xlen = 0;
    std::memcpy(&xlen, buf + 10, 2);
    if (avail < static_cast<size_t>(12 + xlen + 8)) return false;

    uint16_t bsize_minus_1 = 0;
    bool found_bc = false;
    size_t epos = 12;
    size_t eend = 12 + xlen;
    while (epos + 4 <= eend) {
        uint8_t si1 = buf[epos];
        uint8_t si2 = buf[epos + 1];
        uint16_t slen = 0;
        std::memcpy(&slen, buf + epos + 2, 2);
        if (si1 == 66 && si2 == 67 && slen == 2 && epos + 6 <= eend) {
            std::memcpy(&bsize_minus_1, buf + epos + 4, 2);
            found_bc = true;
            break;
        }
        epos += 4 + slen;
    }
    if (!found_bc) return false;
    comp_block_size = static_cast<size_t>(bsize_minus_1) + 1;
    if (comp_block_size < static_cast<size_t>(12 + xlen + 8) || avail < comp_block_size) {
        return false;
    }
    uint32_t expected_isize = 0;
    std::memcpy(&expected_isize, buf + comp_block_size - 4, 4);
    if (expected_isize == 0) {
        uncomp_size = 0;
        return true; // EOF empty BGZF block
    }
    if (expected_isize > out_cap) return false;

    size_t cdata_off = 12 + xlen;
    size_t cdata_len = comp_block_size - cdata_off - 8;
    if (!RawInflater::inflate(buf + cdata_off, cdata_len, out, out_cap, uncomp_size)) {
        return false;
    }
    return uncomp_size == expected_isize;
}

struct BamLinkEdge {
    uint32_t u;
    uint32_t v;
    uint32_t count;       // high-MAPQ end-proximal cross-contig read records
    uint32_t proper_dir;  // outward-facing consistent orientation records
};

// Parse .bai file linear index: returns linear_index[ref_id][interval_16kb] = virtual_offset
inline bool load_bai_linear_index(const std::string& bam_path, std::vector<std::vector<uint64_t>>& lin_idx) {
    std::string bai_path = bam_path + ".bai";
    FILE* fp = std::fopen(bai_path.c_str(), "rb");
    if (!fp && bam_path.size() > 4 && bam_path.substr(bam_path.size() - 4) == ".bam") {
        std::string alt = bam_path.substr(0, bam_path.size() - 4) + ".bai";
        fp = std::fopen(alt.c_str(), "rb");
    }
    if (!fp) return false;

    char magic[4];
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "BAI\1", 4) != 0) {
        std::fclose(fp);
        return false;
    }
    int32_t n_ref = 0;
    if (std::fread(&n_ref, 4, 1, fp) != 1 || n_ref < 0 || n_ref > 50000000) {
        std::fclose(fp);
        return false;
    }
    lin_idx.assign(n_ref, {});
    for (int32_t r = 0; r < n_ref; ++r) {
        int32_t n_bin = 0;
        if (std::fread(&n_bin, 4, 1, fp) != 1 || n_bin < 0) {
            std::fclose(fp);
            return false;
        }
        for (int32_t b = 0; b < n_bin; ++b) {
            uint32_t bin_id = 0;
            int32_t n_chunk = 0;
            if (std::fread(&bin_id, 4, 1, fp) != 1 || std::fread(&n_chunk, 4, 1, fp) != 1 || n_chunk < 0) {
                std::fclose(fp);
                return false;
            }
            if (std::fseek(fp, static_cast<long>(n_chunk) * 16L, SEEK_CUR) != 0) {
                std::fclose(fp);
                return false;
            }
        }
        int32_t n_intv = 0;
        if (std::fread(&n_intv, 4, 1, fp) != 1 || n_intv < 0 || n_intv > 10000000) {
            std::fclose(fp);
            return false;
        }
        if (n_intv > 0) {
            lin_idx[r].resize(n_intv);
            if (std::fread(lin_idx[r].data(), 8, n_intv, fp) != static_cast<size_t>(n_intv)) {
                std::fclose(fp);
                return false;
            }
        }
    }
    std::fclose(fp);
    return true;
}

// Helper stream reader positioned by virtual offset (coffset << 16 | uoffset)
// Includes a 2-block LRU cache so crossing/revisiting adjacent BGZF blocks never re-decompresses.
class BgzfVirtualReader {
public:
    struct CachedBlock {
        uint64_t coffset = UINT64_MAX;
        size_t comp_len = 0;
        size_t uncomp_len = 0;
        uint8_t data[65536];
    };

    FILE* fp = nullptr;
    uint64_t file_size = 0;
    CachedBlock slots[2];
    int active_slot = 0;
    size_t cur_uoffset = 0;
    uint8_t comp_buf[65536 + 256];

    bool open(const std::string& path) {
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        if (fseeko(fp, 0, SEEK_END) != 0) {
            std::fclose(fp);
            fp = nullptr;
            return false;
        }
        off_t sz = ftello(fp);
        if (sz <= 0) {
            std::fclose(fp);
            fp = nullptr;
            return false;
        }
        file_size = static_cast<uint64_t>(sz);
        fseeko(fp, 0, SEEK_SET);
        return true;
    }

    ~BgzfVirtualReader() {
        if (fp) std::fclose(fp);
    }

    bool seek_virtual(uint64_t voff) {
        uint64_t coff = voff >> 16;
        size_t uoff = static_cast<size_t>(voff & 0xFFFFu);
        for (int s = 0; s < 2; ++s) {
            if (slots[s].coffset == coff) {
                if (uoff <= slots[s].uncomp_len) {
                    active_slot = s;
                    cur_uoffset = uoff;
                    return true;
                }
                return false;
            }
        }
        if (!load_block_at(coff)) return false;
        if (uoff > slots[active_slot].uncomp_len) return false;
        cur_uoffset = uoff;
        return true;
    }

    bool load_block_at(uint64_t coff) {
        for (int s = 0; s < 2; ++s) {
            if (slots[s].coffset == coff) {
                active_slot = s;
                cur_uoffset = 0;
                return true;
            }
        }
        if (coff >= file_size) return false;
        if (fseeko(fp, static_cast<off_t>(coff), SEEK_SET) != 0) return false;
        size_t to_read = static_cast<size_t>(std::min<uint64_t>(65536 + 64, file_size - coff));
        if (to_read < 28) return false;
        if (std::fread(comp_buf, 1, 28, fp) != 28) return false;
        if (comp_buf[0] != 0x1f || comp_buf[1] != 0x8b || comp_buf[2] != 0x08 || (comp_buf[3] & 0x04) == 0) {
            return false;
        }
        uint16_t xlen = 0;
        std::memcpy(&xlen, comp_buf + 10, 2);
        size_t need_hdr = 12 + static_cast<size_t>(xlen);
        if (need_hdr > 28) {
            if (coff + need_hdr > file_size) return false;
            if (std::fread(comp_buf + 28, 1, need_hdr - 28, fp) != need_hdr - 28) return false;
        }
        uint16_t bsize_m1 = 0;
        bool ok_bc = false;
        size_t ep = 12;
        while (ep + 4 <= need_hdr) {
            uint16_t slen = 0;
            std::memcpy(&slen, comp_buf + ep + 2, 2);
            if (comp_buf[ep] == 66 && comp_buf[ep + 1] == 67 && slen == 2 && ep + 6 <= need_hdr) {
                std::memcpy(&bsize_m1, comp_buf + ep + 4, 2);
                ok_bc = true;
                break;
            }
            ep += 4 + slen;
        }
        if (!ok_bc) return false;
        size_t bsize = static_cast<size_t>(bsize_m1) + 1;
        size_t already = std::max<size_t>(28, need_hdr);
        if (bsize > already) {
            if (coff + bsize > file_size) return false;
            if (std::fread(comp_buf + already, 1, bsize - already, fp) != bsize - already) return false;
        }

        int dst_slot = 1 - active_slot;
        size_t comp_sz = 0, uncomp_sz = 0;
        if (!decompress_bgzf_block(comp_buf, bsize, slots[dst_slot].data, 65536, comp_sz, uncomp_sz)) {
            return false;
        }
        slots[dst_slot].coffset = coff;
        slots[dst_slot].comp_len = comp_sz;
        slots[dst_slot].uncomp_len = uncomp_sz;
        active_slot = dst_slot;
        cur_uoffset = 0;
        return true;
    }

    uint64_t tell_virtual() const {
        return (slots[active_slot].coffset << 16) | static_cast<uint64_t>(cur_uoffset);
    }

    bool read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            while (cur_uoffset >= slots[active_slot].uncomp_len) {
                uint64_t next_coff = slots[active_slot].coffset + slots[active_slot].comp_len;
                if (next_coff >= file_size) return false;
                if (!load_block_at(next_coff)) return false;
                if (slots[active_slot].uncomp_len == 0) return false;
            }
            size_t avail = slots[active_slot].uncomp_len - cur_uoffset;
            size_t take = std::min(rem, avail);
            std::memcpy(out, slots[active_slot].data + cur_uoffset, take);
            out += take;
            cur_uoffset += take;
            rem -= take;
        }
        return true;
    }

    bool skip_bytes(size_t n) {
        size_t rem = n;
        while (rem > 0) {
            while (cur_uoffset >= slots[active_slot].uncomp_len) {
                uint64_t next_coff = slots[active_slot].coffset + slots[active_slot].comp_len;
                if (next_coff >= file_size) return false;
                if (!load_block_at(next_coff)) return false;
                if (slots[active_slot].uncomp_len == 0) return false;
            }
            size_t avail = slots[active_slot].uncomp_len - cur_uoffset;
            size_t take = std::min(rem, avail);
            cur_uoffset += take;
            rem -= take;
        }
        return true;
    }
};

// Extract cross-contig end-proximal paired-end links across all BAMs using .bai linear index!
inline void extract_bam_links(
    const std::vector<std::string>& bam_paths,
    const std::unordered_map<std::string, uint32_t>& contig_name_to_id,
    const std::vector<uint32_t>& /*contig_lens*/,
    const std::vector<float>& sample_depths, // flat [n_contigs * n_samples], may be empty
    int n_samples,
    int n_threads,
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>>& global_pair_counts)
{
    constexpr int32_t END_WIN = 1000;
    constexpr uint8_t MIN_MAPQ = 20;

    for (size_t b_idx = 0; b_idx < bam_paths.size(); ++b_idx) {
        const std::string& bam_path = bam_paths[b_idx];
        BgzfVirtualReader hdr_reader;
        if (!hdr_reader.open(bam_path) || !hdr_reader.load_block_at(0)) continue;

        char magic[4];
        if (!hdr_reader.read_bytes(magic, 4) || std::memcmp(magic, "BAM\1", 4) != 0) continue;
        uint32_t l_text = 0;
        if (!hdr_reader.read_bytes(&l_text, 4)) continue;
        if (!hdr_reader.skip_bytes(l_text)) continue;

        uint32_t n_ref = 0;
        if (!hdr_reader.read_bytes(&n_ref, 4) || n_ref > 50000000) continue;

        std::vector<int32_t> ref_to_contig(n_ref, -1);
        std::vector<int32_t> ref_lens(n_ref, 0);
        std::string tmp_name;
        bool hdr_ok = true;
        for (uint32_t r = 0; r < n_ref; ++r) {
            uint32_t l_name = 0;
            if (!hdr_reader.read_bytes(&l_name, 4) || l_name == 0 || l_name > 65536) { hdr_ok = false; break; }
            tmp_name.resize(l_name);
            if (!hdr_reader.read_bytes(tmp_name.data(), l_name)) { hdr_ok = false; break; }
            int32_t l_ref = 0;
            if (!hdr_reader.read_bytes(&l_ref, 4)) { hdr_ok = false; break; }
            ref_lens[r] = l_ref;
            if (!tmp_name.empty() && tmp_name.back() == '\0') tmp_name.pop_back();
            size_t sp = tmp_name.find_first_of(" \t\r\n");
            if (sp != std::string::npos) tmp_name.resize(sp);
            auto it = contig_name_to_id.find(tmp_name);
            if (it != contig_name_to_id.end()) {
                ref_to_contig[r] = static_cast<int32_t>(it->second);
            }
        }
        if (!hdr_ok) continue;
        uint64_t data_start_voff = hdr_reader.tell_virtual();

        std::vector<std::vector<uint64_t>> lin_idx;
        bool has_bai = load_bai_linear_index(bam_path, lin_idx) && (lin_idx.size() == n_ref);

        if (has_bai) {
            // Build targeted scan intervals: (ref_id, start_voff, min_pos, max_pos)
            struct ScanTask {
                int32_t ref_id;
                uint64_t start_voff;
                int32_t min_pos;
                int32_t max_pos;
            };
            std::vector<ScanTask> tasks;
            tasks.reserve(n_ref * 2);

            for (uint32_t r = 0; r < n_ref; ++r) {
                int32_t cid = ref_to_contig[r];
                if (cid < 0) continue;
                int32_t L = ref_lens[r];
                if (L < 800) continue;

                // Skip contigs with exact zero depth in this sample if depth table matches sample count
                if (!sample_depths.empty() && static_cast<int>(b_idx) < n_samples) {
                    float d = sample_depths[static_cast<size_t>(cid) * n_samples + b_idx];
                    if (d <= 0.0f) continue;
                }

                const auto& iv = lin_idx[r];
                if (iv.empty()) continue;

                auto first_nonzero_from = [&](size_t k0) -> uint64_t {
                    for (size_t k = k0; k < iv.size(); ++k) {
                        if (iv[k] != 0) return iv[k];
                    }
                    return 0;
                };

                if (L <= 2 * END_WIN + 4096) {
                    uint64_t v0 = first_nonzero_from(0);
                    if (v0 != 0) {
                        tasks.push_back({static_cast<int32_t>(r), v0, 0, L});
                    }
                } else {
                    // Left end [0, END_WIN)
                    if (iv[0] != 0) {
                        tasks.push_back({static_cast<int32_t>(r), iv[0], 0, END_WIN});
                    }
                    // Right end [L - END_WIN, L)
                    size_t k_right = static_cast<size_t>(std::max(0, L - END_WIN)) >> 14;
                    uint64_t vr = (k_right < iv.size()) ? first_nonzero_from(k_right) : 0;
                    if (vr != 0) {
                        // If vr equals iv[0] and k_right == 0, merge into two-end check on same scan
                        if (!tasks.empty() && tasks.back().ref_id == static_cast<int32_t>(r) && tasks.back().start_voff == vr) {
                            tasks.back().max_pos = L; // scan whole short-interval contig (<16kb), filter pos inside loop
                        } else {
                            tasks.push_back({static_cast<int32_t>(r), vr, L - END_WIN, L});
                        }
                    }
                }
            }

            // Sort tasks by virtual offset so each thread streams forward sequentially in file order!
            std::sort(tasks.begin(), tasks.end(), [](const ScanTask& a, const ScanTask& b) {
                if (a.start_voff != b.start_voff) return a.start_voff < b.start_voff;
                return a.ref_id < b.ref_id;
            });

            std::vector<std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>>> thread_maps(n_threads);

            #pragma omp parallel num_threads(n_threads)
            {
                int tid = omp_get_thread_num();
                auto& local_map = thread_maps[tid];
                BgzfVirtualReader reader;
                if (reader.open(bam_path)) {
                    size_t n_tasks = tasks.size();
                    size_t t_begin = (n_tasks * tid) / n_threads;
                    size_t t_end = (n_tasks * (tid + 1)) / n_threads;

                    uint8_t rec_hdr[36];
                    for (size_t ti = t_begin; ti < t_end; ++ti) {
                        const auto& task = tasks[ti];
                        // Notice: if current reader position is already <= task.start_voff within same block, seek_virtual reuses cached block!
                        if (!reader.seek_virtual(task.start_voff)) continue;
                        int32_t target_r = task.ref_id;
                        int32_t L1 = ref_lens[target_r];
                        uint32_t c1 = static_cast<uint32_t>(ref_to_contig[target_r]);

                        while (true) {
                            if (!reader.read_bytes(rec_hdr, 36)) break;
                            uint32_t block_size = 0;
                            int32_t refID = 0, pos = 0, next_refID = 0, next_pos = 0;
                            uint8_t mapq = rec_hdr[13];
                            uint16_t flag = 0;
                            int32_t l_seq = 0;

                            std::memcpy(&block_size, rec_hdr + 0, 4);
                            std::memcpy(&refID, rec_hdr + 4, 4);
                            std::memcpy(&pos, rec_hdr + 8, 4);
                            std::memcpy(&flag, rec_hdr + 18, 2);
                            std::memcpy(&l_seq, rec_hdr + 20, 4);
                            std::memcpy(&next_refID, rec_hdr + 24, 4);
                            std::memcpy(&next_pos, rec_hdr + 28, 4);

                            if (block_size < 32) break;
                            size_t rem_rec = block_size - 32;

                            if (refID < 0 || refID > target_r) {
                                reader.skip_bytes(rem_rec);
                                break;
                            }
                            if (refID < target_r) {
                                if (!reader.skip_bytes(rem_rec)) break;
                                continue;
                            }
                            // refID == target_r
                            if (pos >= task.max_pos) {
                                reader.skip_bytes(rem_rec);
                                break;
                            }

                            // Check if near either end of c1 and cross-contig mapped
                            bool near_left1 = (pos < END_WIN);
                            int32_t read_len_est = (l_seq > 0) ? l_seq : 150;
                            bool near_right1 = (pos + read_len_est > L1 - END_WIN);
                            if ((near_left1 || near_right1) && pos >= task.min_pos &&
                                mapq >= MIN_MAPQ && (flag & 0x90Cu) == 0 &&
                                next_refID >= 0 && next_refID < static_cast<int32_t>(n_ref) &&
                                next_refID != refID)
                            {
                                int32_t c2_signed = ref_to_contig[next_refID];
                                if (c2_signed >= 0) {
                                    int32_t L2 = ref_lens[next_refID];
                                    bool near_left2 = (next_pos < END_WIN);
                                    bool near_right2 = (next_pos + read_len_est > L2 - END_WIN);
                                    if (L2 >= 800 && (near_left2 || near_right2)) {
                                        // Check outward orientation:
                                        // If near right end (and not short contig ambiguous), forward strand (!(flag&16)) points outward
                                        // If near left end, reverse strand (flag&16) points outward
                                        bool rev1 = (flag & 0x10u) != 0;
                                        bool rev2 = (flag & 0x20u) != 0;
                                        bool out1 = (near_right1 && !rev1) || (near_left1 && rev1);
                                        bool out2 = (near_right2 && !rev2) || (near_left2 && rev2);
                                        uint32_t c2 = static_cast<uint32_t>(c2_signed);
                                        uint32_t lo = std::min(c1, c2);
                                        uint32_t hi = std::max(c1, c2);
                                        uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
                                        auto& entry = local_map[key];
                                        entry.first += 1;
                                        if (out1 && out2) entry.second += 1;
                                    }
                                }
                            }
                            if (!reader.skip_bytes(rem_rec)) break;
                        }
                    }
                }
            }

            for (int t = 0; t < n_threads; ++t) {
                for (const auto& kv : thread_maps[t]) {
                    auto& dst = global_pair_counts[kv.first];
                    dst.first += kv.second.first;
                    dst.second += kv.second.second;
                }
            }
        } else {
            // Fallback without .bai: stream from data_start_voff sequentially
            BgzfVirtualReader reader;
            if (!reader.open(bam_path) || !reader.seek_virtual(data_start_voff)) continue;
            uint8_t rec_hdr[36];
            while (reader.read_bytes(rec_hdr, 36)) {
                uint32_t block_size = 0;
                int32_t refID = 0, pos = 0, next_refID = 0, next_pos = 0;
                uint8_t mapq = rec_hdr[13];
                uint16_t flag = 0;
                int32_t l_seq = 0;
                std::memcpy(&block_size, rec_hdr + 0, 4);
                std::memcpy(&refID, rec_hdr + 4, 4);
                std::memcpy(&pos, rec_hdr + 8, 4);
                std::memcpy(&flag, rec_hdr + 18, 2);
                std::memcpy(&l_seq, rec_hdr + 20, 4);
                std::memcpy(&next_refID, rec_hdr + 24, 4);
                std::memcpy(&next_pos, rec_hdr + 28, 4);
                if (block_size < 32) break;
                size_t rem_rec = block_size - 32;

                if (refID >= 0 && refID < static_cast<int32_t>(n_ref) &&
                    next_refID >= 0 && next_refID < static_cast<int32_t>(n_ref) &&
                    refID != next_refID && mapq >= MIN_MAPQ && (flag & 0x90Cu) == 0)
                {
                    int32_t c1_s = ref_to_contig[refID];
                    int32_t c2_s = ref_to_contig[next_refID];
                    if (c1_s >= 0 && c2_s >= 0) {
                        int32_t L1 = ref_lens[refID], L2 = ref_lens[next_refID];
                        int32_t rlen = (l_seq > 0) ? l_seq : 150;
                        bool nl1 = (pos < END_WIN), nr1 = (pos + rlen > L1 - END_WIN);
                        bool nl2 = (next_pos < END_WIN), nr2 = (next_pos + rlen > L2 - END_WIN);
                        if (L1 >= 800 && L2 >= 800 && (nl1 || nr1) && (nl2 || nr2)) {
                            bool rev1 = (flag & 0x10u) != 0, rev2 = (flag & 0x20u) != 0;
                            bool out1 = (nr1 && !rev1) || (nl1 && rev1);
                            bool out2 = (nr2 && !rev2) || (nl2 && rev2);
                            uint32_t lo = std::min<uint32_t>(c1_s, c2_s);
                            uint32_t hi = std::max<uint32_t>(c1_s, c2_s);
                            uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
                            auto& dst = global_pair_counts[key];
                            dst.first += 1;
                            if (out1 && out2) dst.second += 1;
                        }
                    }
                }
                if (!reader.skip_bytes(rem_rec)) break;
            }
        }
    }
}

} // namespace prismbin

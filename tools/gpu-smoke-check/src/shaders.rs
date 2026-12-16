//! Modular WGSL shader composers for the 5 Stage 1 `wgpu` smoke-check gates.
//!
//! All WGSL modules avoid hardware `f64` (`SHADER_F64`), avoid 64-bit atomics in
//! `var<workgroup>`, avoid GPU transcendental SFU calls in FFTs (using host-precomputed
//! `f64 -> f32` twiddle lookup tables), and query `@builtin(subgroup_size)` dynamically.

/// Common WGSL fixed-point conversion helper (`f32` -> signed 64-bit two's-complement
/// scaled by `2^32`, represented as `vec2<u32>(lo, hi)` without requiring `SHADER_INT64`).
pub const FIXED_POINT_CONVERSION_WGSL: &str = r#"
fn f32_to_fixed_u32x2(val: f32) -> vec2<u32> {
    if (val == 0.0) {
        return vec2<u32>(0u, 0u);
    }
    let abs_v: f32 = abs(val);
    let hi_mag: u32 = u32(abs_v);
    let frac: f32 = abs_v - f32(hi_mag);
    let lo_mag: u32 = u32(frac * 4294967296.0);
    if (val < 0.0) {
        let neg_lo: u32 = (~lo_mag) + 1u;
        let carry: u32 = select(0u, 1u, neg_lo == 0u);
        let neg_hi: u32 = (~hi_mag) + carry;
        return vec2<u32>(neg_lo, neg_hi);
    }
    return vec2<u32>(lo_mag, hi_mag);
}
"#;

pub const PAIR_RECORD_STRUCT_WGSL: &str = r#"
struct PairParams {
    num_pairs: u32,
    num_atoms: u32,
    _pad0: u32,
    _pad1: u32,
}

struct PairRecord {
    atom_i: u32,
    atom_j: u32,
    fx: f32,
    fy: f32,
    fz: f32,
    energy: f32,
    _pad0: u32,
    _pad1: u32,
}
"#;

/// Gate 2A: Lock-free `SplitU32CarryAtomic` (`2 x atomic<u32>`) fixed-point force & energy kernel.
/// Runs on every `wgpu` backend (Vulkan, Metal, Lavapipe).
pub fn compose_split_u32_accum_wgsl() -> String {
    format!(
        r#"
{FIXED_POINT_CONVERSION_WGSL}
{PAIR_RECORD_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> params: PairParams;
@group(0) @binding(1) var<storage, read> pairs: array<PairRecord>;
@group(0) @binding(2) var<storage, read_write> accum_u32: array<atomic<u32>>;

fn atomic_add_fixed_split(slot: u32, delta: vec2<u32>) {{
    let lo_idx: u32 = slot * 2u;
    let hi_idx: u32 = lo_idx + 1u;
    let old_lo: u32 = atomicAdd(&accum_u32[lo_idx], delta.x);
    let sum_lo: u32 = old_lo + delta.x;
    let carry: u32 = select(0u, 1u, sum_lo < old_lo);
    atomicAdd(&accum_u32[hi_idx], delta.y + carry);
}}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx: u32 = gid.x;
    if (idx >= params.num_pairs) {{
        return;
    }}
    let p: PairRecord = pairs[idx];
    let base_i: u32 = p.atom_i * 3u;
    let base_j: u32 = p.atom_j * 3u;
    let energy_slot: u32 = params.num_atoms * 3u;

    atomic_add_fixed_split(base_i + 0u, f32_to_fixed_u32x2(p.fx));
    atomic_add_fixed_split(base_i + 1u, f32_to_fixed_u32x2(p.fy));
    atomic_add_fixed_split(base_i + 2u, f32_to_fixed_u32x2(p.fz));

    atomic_add_fixed_split(base_j + 0u, f32_to_fixed_u32x2(-p.fx));
    atomic_add_fixed_split(base_j + 1u, f32_to_fixed_u32x2(-p.fy));
    atomic_add_fixed_split(base_j + 2u, f32_to_fixed_u32x2(-p.fz));

    atomic_add_fixed_split(energy_slot, f32_to_fixed_u32x2(p.energy));
}}
"#
    )
}

/// Gate 2B: `NativeU64Atomic` (`atomic<u64>` on global storage buffer) fixed-point force & energy kernel.
/// Requires `wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS`.
pub fn compose_native_u64_accum_wgsl() -> String {
    format!(
        r#"
{FIXED_POINT_CONVERSION_WGSL}
{PAIR_RECORD_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> params: PairParams;
@group(0) @binding(1) var<storage, read> pairs: array<PairRecord>;
@group(0) @binding(2) var<storage, read_write> accum_u64: array<atomic<u64>>;

fn atomic_add_fixed_u64(slot: u32, delta: vec2<u32>) {{
    let packed: u64 = (u64(delta.y) << 32u) | u64(delta.x);
    atomicAdd(&accum_u64[slot], packed);
}}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx: u32 = gid.x;
    if (idx >= params.num_pairs) {{
        return;
    }}
    let p: PairRecord = pairs[idx];
    let base_i: u32 = p.atom_i * 3u;
    let base_j: u32 = p.atom_j * 3u;
    let energy_slot: u32 = params.num_atoms * 3u;

    atomic_add_fixed_u64(base_i + 0u, f32_to_fixed_u32x2(p.fx));
    atomic_add_fixed_u64(base_i + 1u, f32_to_fixed_u32x2(p.fy));
    atomic_add_fixed_u64(base_i + 2u, f32_to_fixed_u32x2(p.fz));

    atomic_add_fixed_u64(base_j + 0u, f32_to_fixed_u32x2(-p.fx));
    atomic_add_fixed_u64(base_j + 1u, f32_to_fixed_u32x2(-p.fy));
    atomic_add_fixed_u64(base_j + 2u, f32_to_fixed_u32x2(-p.fz));

    atomic_add_fixed_u64(energy_slot, f32_to_fixed_u32x2(p.energy));
}}
"#
    )
}

/// Audited `DF64` (`vec2<f32>` double-float arithmetic via `fma()`) prelude.
///
/// Critical cross-vendor rule (surfaced on Apple Metal, where `wgpu-hal` compiles MSL with
/// `MTLCompileOptions.fastMathEnabled = true` by default, and guarding Vulkan SPIR-V drivers
/// since Naga does not emit `OpDecorate NoContraction`): intermediate rounded IEEE-754 sums
/// and products in Knuth `two_sum`, `quick_two_sum`, and `two_prod` MUST pass through
/// `opaque_f32(x, zm)` (`bitcast<f32>(bitcast<u32>(x) ^ zm)` with `zm = 0u` loaded from a
/// runtime uniform buffer) so shader compilers cannot algebraically reassociate `(a + b) - a -> b`
/// or fold `fma(a, b, -(a * b)) -> 0.0`.
pub const TWO_PROD_FMA_WGSL: &str = r#"
fn two_prod(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let p: f32 = opaque_f32(a * b, zm);
    let e: f32 = opaque_f32(fma(a, b, -p), zm);
    return vec2<f32>(p, e);
}
"#;

/// FMA-free Veltkamp-Dekker (`2^12 + 1 = 4097.0`) exact 24-bit `f32` product split for software
/// Vulkan (`lavapipe` / Mesa `gallivm`), where SPIR-V `Fma` can be lowered to unfused `a * b + c`.
pub const TWO_PROD_DEKKER_WGSL: &str = r#"
fn dekker_split(a: f32, zm: u32) -> vec2<f32> {
    let c: f32 = opaque_f32(4097.0 * a, zm);
    let abig: f32 = opaque_f32(c - a, zm);
    let ahi: f32 = opaque_f32(c - abig, zm);
    let alo: f32 = opaque_f32(a - ahi, zm);
    return vec2<f32>(ahi, alo);
}

fn two_prod(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let p: f32 = opaque_f32(a * b, zm);
    let sa: vec2<f32> = dekker_split(a, zm);
    let sb: vec2<f32> = dekker_split(b, zm);
    let e1: f32 = opaque_f32(p - opaque_f32(sa.x * sb.x, zm), zm);
    let e2: f32 = opaque_f32(e1 - opaque_f32(sa.y * sb.x, zm), zm);
    let e3: f32 = opaque_f32(e2 - opaque_f32(sa.x * sb.y, zm), zm);
    let e: f32 = opaque_f32(opaque_f32(sa.y * sb.y, zm) - e3, zm);
    return vec2<f32>(p, e);
}
"#;

pub const DF64_CORE_WGSL: &str = r#"
fn opaque_f32(x: f32, zm: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zm);
}

fn quick_two_sum(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let s: f32 = opaque_f32(a + b, zm);
    let t: f32 = opaque_f32(s - a, zm);
    let e: f32 = opaque_f32(b - t, zm);
    return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let s: f32 = opaque_f32(a + b, zm);
    let v: f32 = opaque_f32(s - a, zm);
    let sv: f32 = opaque_f32(s - v, zm);
    let av: f32 = opaque_f32(a - sv, zm);
    let bv: f32 = opaque_f32(b - v, zm);
    return vec2<f32>(s, opaque_f32(av + bv, zm));
}

fn df64_add(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    let s: vec2<f32> = two_sum(a.x, b.x, zm);
    let t: vec2<f32> = two_sum(a.y, b.y, zm);
    let c: vec2<f32> = quick_two_sum(s.x, opaque_f32(s.y + t.x, zm), zm);
    return quick_two_sum(c.x, opaque_f32(c.y + t.y, zm), zm);
}

fn df64_neg(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.x, -a.y);
}

fn df64_sub(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    return df64_add(a, df64_neg(b), zm);
}

fn df64_mul(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    let p: vec2<f32> = two_prod(a.x, b.x, zm);
    let cross: f32 = opaque_f32(opaque_f32(a.x * b.y, zm) + opaque_f32(a.y * b.x, zm), zm);
    let err: f32 = opaque_f32(p.y + cross, zm);
    return quick_two_sum(p.x, err, zm);
}

fn df64_div(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    let q1: f32 = opaque_f32(a.x / b.x, zm);
    let r1: vec2<f32> = df64_sub(a, df64_mul(b, vec2<f32>(q1, 0.0), zm), zm);
    let q2: f32 = opaque_f32(r1.x / b.x, zm);
    let r2: vec2<f32> = df64_sub(r1, df64_mul(b, vec2<f32>(q2, 0.0), zm), zm);
    let q3: f32 = opaque_f32(r2.x / b.x, zm);
    let s12: vec2<f32> = quick_two_sum(q1, q2, zm);
    return df64_add(s12, vec2<f32>(q3, 0.0), zm);
}

fn df64_sqrt(a: vec2<f32>, zm: u32) -> vec2<f32> {
    if (a.x <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let x0: vec2<f32> = vec2<f32>(opaque_f32(sqrt(a.x), zm), 0.0);
    let half: vec2<f32> = vec2<f32>(0.5, 0.0);
    let x1: vec2<f32> = df64_mul(half, df64_add(x0, df64_div(a, x0, zm), zm), zm);
    return df64_mul(half, df64_add(x1, df64_div(a, x1, zm), zm), zm);
}

struct Df64Vec3 {
    x: vec2<f32>,
    y: vec2<f32>,
    z: vec2<f32>,
}

fn df64v3_add(a: Df64Vec3, b: Df64Vec3, zm: u32) -> Df64Vec3 {
    return Df64Vec3(df64_add(a.x, b.x, zm), df64_add(a.y, b.y, zm), df64_add(a.z, b.z, zm));
}

fn df64v3_sub(a: Df64Vec3, b: Df64Vec3, zm: u32) -> Df64Vec3 {
    return Df64Vec3(df64_sub(a.x, b.x, zm), df64_sub(a.y, b.y, zm), df64_sub(a.z, b.z, zm));
}

fn df64v3_scale(v: Df64Vec3, s: vec2<f32>, zm: u32) -> Df64Vec3 {
    return Df64Vec3(df64_mul(v.x, s, zm), df64_mul(v.y, s, zm), df64_mul(v.z, s, zm));
}

fn df64v3_dot(a: Df64Vec3, b: Df64Vec3, zm: u32) -> vec2<f32> {
    return df64_add(df64_add(df64_mul(a.x, b.x, zm), df64_mul(a.y, b.y, zm), zm), df64_mul(a.z, b.z, zm), zm);
}

fn df64v3_cross(a: Df64Vec3, b: Df64Vec3, zm: u32) -> Df64Vec3 {
    return Df64Vec3(
        df64_sub(df64_mul(a.y, b.z, zm), df64_mul(a.z, b.y, zm), zm),
        df64_sub(df64_mul(a.z, b.x, zm), df64_mul(a.x, b.z, zm), zm),
        df64_sub(df64_mul(a.x, b.y, zm), df64_mul(a.y, b.x, zm), zm),
    );
}

fn df64v3_normalize(v: Df64Vec3, zm: u32) -> Df64Vec3 {
    let inv_len: vec2<f32> = df64_div(vec2<f32>(1.0, 0.0), df64_sqrt(df64v3_dot(v, v, zm), zm), zm);
    return df64v3_scale(v, inv_len, zm);
}
"#;

/// Gate 3A: 1-element device-initialization `df64` precision micro-probe.
/// Detects fast-math `two_sum` algebraic contraction (`(a + b) - a -> b`) and verifies whether
/// `two_prod` preserves the low-order 24-bit product tail (allowing automatic fallback from
/// `hardware-fma` to `dekker-split-4097` if a driver lowers `fma()` to unfused `a * b + c`).
pub fn compose_df64_micro_probe_wgsl(use_dekker_no_fma: bool) -> String {
    let two_prod_impl = if use_dekker_no_fma {
        TWO_PROD_DEKKER_WGSL
    } else {
        TWO_PROD_FMA_WGSL
    };
    let df64_prelude = DF64_CORE_WGSL.replace("fn df64_add", &format!("{two_prod_impl}\nfn df64_add"));
    format!(
        r#"
{df64_prelude}

struct Df64ProbeParams {{
    a_sum: f32,
    b_sum: f32,
    a_prod: f32,
    b_prod: f32,
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

@group(0) @binding(0) var<uniform> params: Df64ProbeParams;
@group(0) @binding(1) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x > 0u) {{
        return;
    }}
    let s: vec2<f32> = two_sum(params.a_sum, params.b_sum, params.zero_mask);
    let p: vec2<f32> = two_prod(params.a_prod, params.b_prod, params.zero_mask);
    probe_out[0] = vec4<f32>(s.x, s.y, p.x, p.y);
}}
"#
    )
}

/// Gate 3B: Stiff 3D harmonic oscillator + analytic `SETTLE` position & velocity projection
/// in `DF64` at a 50 nm split-coordinate (`posq` + `posq_correction`) offset.
/// Hardware GPUs use `fma(a, b, -p)` (`use_dekker_no_fma = false`), while software Vulkan
/// (`lavapipe`) uses Veltkamp-Dekker 12-bit splitting (`use_dekker_no_fma = true`).
pub fn compose_df64_settle_oscillator_wgsl(use_dekker_no_fma: bool) -> String {
    let two_prod_impl = if use_dekker_no_fma {
        TWO_PROD_DEKKER_WGSL
    } else {
        TWO_PROD_FMA_WGSL
    };
    format!(
        r#"
fn opaque_f32_head(x: f32, zm: u32) -> f32 {{
    return bitcast<f32>(bitcast<u32>(x) ^ zm);
}}
{DF64_CORE_WGSL}
"#,
    )
    .replace("fn df64_add", &format!("{two_prod_impl}\nfn df64_add"))
    + &format!(
        r#"
struct SettleParams {{
    num_molecules: u32,
    steps_per_dispatch: u32,
    zero_mask: u32,
    _pad1: u32,
    dt: vec2<f32>,
    inv_dt: vec2<f32>,
    m_o: vec2<f32>,
    m_h: vec2<f32>,
    inv_m_total: vec2<f32>,
    inv_m_o: vec2<f32>,
    inv_m_h: vec2<f32>,
    k_spring: vec2<f32>,
    r_oh: vec2<f32>,
    r_hh: vec2<f32>,
    ra: vec2<f32>,
    rb: vec2<f32>,
    rc: vec2<f32>,
    inv_ra: vec2<f32>,
}}

@group(0) @binding(0) var<uniform> params: SettleParams;
@group(0) @binding(1) var<storage, read_write> posq: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> posq_corr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_df64: array<vec4<f32>>; // 2 vec4s per atom: (vx.xy, vy.xy), (vz.xy, 0, 0)
@group(0) @binding(4) var<storage, read> anchor_hi: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> anchor_lo: array<vec4<f32>>;

fn load_pos(atom: u32) -> Df64Vec3 {{
    let hi: vec4<f32> = posq[atom];
    let lo: vec4<f32> = posq_corr[atom];
    return Df64Vec3(vec2<f32>(hi.x, lo.x), vec2<f32>(hi.y, lo.y), vec2<f32>(hi.z, lo.z));
}}

fn store_pos(atom: u32, p: Df64Vec3, q: f32) {{
    posq[atom] = vec4<f32>(p.x.x, p.y.x, p.z.x, q);
    posq_corr[atom] = vec4<f32>(p.x.y, p.y.y, p.z.y, 0.0);
}}

fn load_vel(atom: u32) -> Df64Vec3 {{
    let v0: vec4<f32> = vel_df64[atom * 2u];
    let v1: vec4<f32> = vel_df64[atom * 2u + 1u];
    return Df64Vec3(vec2<f32>(v0.x, v0.y), vec2<f32>(v0.z, v0.w), vec2<f32>(v1.x, v1.y));
}}

fn store_vel(atom: u32, v: Df64Vec3) {{
    vel_df64[atom * 2u] = vec4<f32>(v.x.x, v.x.y, v.y.x, v.y.y);
    vel_df64[atom * 2u + 1u] = vec4<f32>(v.z.x, v.z.y, 0.0, 0.0);
}}

fn spring_force(atom: u32, pos: Df64Vec3, zm: u32) -> Df64Vec3 {{
    let ahi: vec4<f32> = anchor_hi[atom];
    let alo: vec4<f32> = anchor_lo[atom];
    // Split-coordinate displacement: (pos_hi - anchor_hi) + (pos_lo - anchor_lo)
    let dx: vec2<f32> = df64_add(two_sum(pos.x.x, -ahi.x, zm), two_sum(pos.x.y, -alo.x, zm), zm);
    let dy: vec2<f32> = df64_add(two_sum(pos.y.x, -ahi.y, zm), two_sum(pos.y.y, -alo.y, zm), zm);
    let dz: vec2<f32> = df64_add(two_sum(pos.z.x, -ahi.z, zm), two_sum(pos.z.y, -alo.z, zm), zm);
    let neg_k: vec2<f32> = df64_neg(params.k_spring);
    return Df64Vec3(df64_mul(neg_k, dx, zm), df64_mul(neg_k, dy, zm), df64_mul(neg_k, dz, zm));
}}

struct MolTriplet {{
    a: Df64Vec3,
    b: Df64Vec3,
    c: Df64Vec3,
}}

// Returns per-atom constrained step displacements `delta_r = r_new - r0` (OpenMM delta form,
// avoiding adding and re-subtracting the 50 nm world offset before computing `v = delta_r / dt`).
fn settle_position_deltas(r0: MolTriplet, delta_trial: MolTriplet, zm: u32) -> MolTriplet {{
    let one: vec2<f32> = vec2<f32>(1.0, 0.0);
    let two: vec2<f32> = vec2<f32>(2.0, 0.0);

    let b0: Df64Vec3 = df64v3_sub(r0.b, r0.a, zm);
    let c0: Df64Vec3 = df64v3_sub(r0.c, r0.a, zm);

    let da: Df64Vec3 = delta_trial.a;
    let db: Df64Vec3 = df64v3_add(b0, delta_trial.b, zm);
    let dc: Df64Vec3 = df64v3_add(c0, delta_trial.c, zm);

    let d_com: Df64Vec3 = df64v3_scale(
        df64v3_add(df64v3_scale(da, params.m_o, zm), df64v3_scale(df64v3_add(db, dc, zm), params.m_h, zm), zm),
        params.inv_m_total,
        zm,
    );

    let a1: Df64Vec3 = df64v3_sub(da, d_com, zm);
    let b1: Df64Vec3 = df64v3_sub(db, d_com, zm);
    let c1: Df64Vec3 = df64v3_sub(dc, d_com, zm);

    let ez: Df64Vec3 = df64v3_normalize(df64v3_cross(b0, c0, zm), zm);
    let ex: Df64Vec3 = df64v3_normalize(df64v3_cross(a1, ez, zm), zm);
    let ey: Df64Vec3 = df64v3_cross(ez, ex, zm);

    let xb0: vec2<f32> = df64v3_dot(b0, ex, zm);
    let yb0: vec2<f32> = df64v3_dot(b0, ey, zm);
    let xc0: vec2<f32> = df64v3_dot(c0, ex, zm);
    let yc0: vec2<f32> = df64v3_dot(c0, ey, zm);

    let za1: vec2<f32> = df64v3_dot(a1, ez, zm);
    let xb1: vec2<f32> = df64v3_dot(b1, ex, zm);
    let yb1: vec2<f32> = df64v3_dot(b1, ey, zm);
    let zb1: vec2<f32> = df64v3_dot(b1, ez, zm);
    let xc1: vec2<f32> = df64v3_dot(c1, ex, zm);
    let yc1: vec2<f32> = df64v3_dot(c1, ey, zm);
    let zc1: vec2<f32> = df64v3_dot(c1, ez, zm);

    let sin_phi: vec2<f32> = df64_mul(za1, params.inv_ra, zm);
    let cos_phi: vec2<f32> = df64_sqrt(df64_sub(one, df64_mul(sin_phi, sin_phi, zm), zm), zm);

    let denom_psi: vec2<f32> = df64_mul(two, df64_mul(params.rc, cos_phi, zm), zm);
    let sin_psi: vec2<f32> = df64_div(df64_sub(zb1, zc1, zm), denom_psi, zm);
    let cos_psi: vec2<f32> = df64_sqrt(df64_sub(one, df64_mul(sin_psi, sin_psi, zm), zm), zm);

    let ya2: vec2<f32> = df64_mul(params.ra, cos_phi, zm);
    let xb2: vec2<f32> = df64_neg(df64_mul(params.rc, cos_psi, zm));
    let xc2: vec2<f32> = df64_neg(xb2);
    let rc_spsi_sphi: vec2<f32> = df64_mul(params.rc, df64_mul(sin_psi, sin_phi, zm), zm);
    let neg_rb_cphi: vec2<f32> = df64_neg(df64_mul(params.rb, cos_phi, zm));
    let yb2: vec2<f32> = df64_sub(neg_rb_cphi, rc_spsi_sphi, zm);
    let yc2: vec2<f32> = df64_add(neg_rb_cphi, rc_spsi_sphi, zm);

    let alpha: vec2<f32> = df64_add(
        df64_sub(df64_mul(xb2, yb0, zm), df64_mul(yb2, xb0, zm), zm),
        df64_sub(df64_mul(xc2, yc0, zm), df64_mul(yc2, xc0, zm), zm),
        zm,
    );
    let beta: vec2<f32> = df64_add(
        df64_add(df64_mul(xb2, xb0, zm), df64_mul(yb2, yb0, zm), zm),
        df64_add(df64_mul(xc2, xc0, zm), df64_mul(yc2, yc0, zm), zm),
        zm,
    );
    let gamma: vec2<f32> = df64_add(
        df64_sub(df64_mul(xb1, yb0, zm), df64_mul(yb1, xb0, zm), zm),
        df64_sub(df64_mul(xc1, yc0, zm), df64_mul(yc1, xc0, zm), zm),
        zm,
    );

    let r2: vec2<f32> = df64_add(df64_mul(alpha, alpha, zm), df64_mul(beta, beta, zm), zm);
    let root: vec2<f32> = df64_sqrt(df64_sub(r2, df64_mul(gamma, gamma, zm), zm), zm);
    let sin_theta: vec2<f32> = df64_div(df64_sub(df64_mul(alpha, root, zm), df64_mul(beta, gamma, zm), zm), r2, zm);
    let cos_theta: vec2<f32> = df64_div(df64_add(df64_mul(beta, root, zm), df64_mul(alpha, gamma, zm), zm), r2, zm);

    let xa3: vec2<f32> = df64_neg(df64_mul(ya2, sin_theta, zm));
    let ya3: vec2<f32> = df64_mul(ya2, cos_theta, zm);
    let xb3: vec2<f32> = df64_sub(df64_mul(xb2, cos_theta, zm), df64_mul(yb2, sin_theta, zm), zm);
    let yb3: vec2<f32> = df64_add(df64_mul(xb2, sin_theta, zm), df64_mul(yb2, cos_theta, zm), zm);
    let xc3: vec2<f32> = df64_sub(df64_mul(xc2, cos_theta, zm), df64_mul(yc2, sin_theta, zm), zm);
    let yc3: vec2<f32> = df64_add(df64_mul(xc2, sin_theta, zm), df64_mul(yc2, cos_theta, zm), zm);

    let delta_a: Df64Vec3 = df64v3_add(
        d_com,
        df64v3_add(df64v3_add(df64v3_scale(ex, xa3, zm), df64v3_scale(ey, ya3, zm), zm), df64v3_scale(ez, za1, zm), zm),
        zm,
    );
    let rel_b_new: Df64Vec3 = df64v3_add(
        d_com,
        df64v3_add(df64v3_add(df64v3_scale(ex, xb3, zm), df64v3_scale(ey, yb3, zm), zm), df64v3_scale(ez, zb1, zm), zm),
        zm,
    );
    let rel_c_new: Df64Vec3 = df64v3_add(
        d_com,
        df64v3_add(df64v3_add(df64v3_scale(ex, xc3, zm), df64v3_scale(ey, yc3, zm), zm), df64v3_scale(ez, zc1, zm), zm),
        zm,
    );
    return MolTriplet(
        delta_a,
        df64v3_sub(rel_b_new, b0, zm),
        df64v3_sub(rel_c_new, c0, zm),
    );
}}

fn settle_velocities(pos: MolTriplet, vel: MolTriplet, zm: u32) -> MolTriplet {{
    let e_ab: Df64Vec3 = df64v3_scale(df64v3_sub(pos.b, pos.a, zm), df64_div(vec2<f32>(1.0, 0.0), params.r_oh, zm), zm);
    let e_ac: Df64Vec3 = df64v3_scale(df64v3_sub(pos.c, pos.a, zm), df64_div(vec2<f32>(1.0, 0.0), params.r_oh, zm), zm);
    let e_bc: Df64Vec3 = df64v3_scale(df64v3_sub(pos.c, pos.b, zm), df64_div(vec2<f32>(1.0, 0.0), params.r_hh, zm), zm);

    let g11: vec2<f32> = df64_add(params.inv_m_o, params.inv_m_h, zm);
    let g22: vec2<f32> = g11;
    let g33: vec2<f32> = df64_add(params.inv_m_h, params.inv_m_h, zm);
    let g12: vec2<f32> = df64_mul(params.inv_m_o, df64v3_dot(e_ab, e_ac, zm), zm);
    let g13: vec2<f32> = df64_neg(df64_mul(params.inv_m_h, df64v3_dot(e_ab, e_bc, zm), zm));
    let g23: vec2<f32> = df64_mul(params.inv_m_h, df64v3_dot(e_ac, e_bc, zm), zm);

    let rhs1: vec2<f32> = df64v3_dot(df64v3_sub(vel.b, vel.a, zm), e_ab, zm);
    let rhs2: vec2<f32> = df64v3_dot(df64v3_sub(vel.c, vel.a, zm), e_ac, zm);
    let rhs3: vec2<f32> = df64v3_dot(df64v3_sub(vel.c, vel.b, zm), e_bc, zm);

    // Symmetric 3x3 cofactor inverse
    let c11: vec2<f32> = df64_sub(df64_mul(g22, g33, zm), df64_mul(g23, g23, zm), zm);
    let c12: vec2<f32> = df64_sub(df64_mul(g13, g23, zm), df64_mul(g12, g33, zm), zm);
    let c13: vec2<f32> = df64_sub(df64_mul(g12, g23, zm), df64_mul(g13, g22, zm), zm);
    let c22: vec2<f32> = df64_sub(df64_mul(g11, g33, zm), df64_mul(g13, g13, zm), zm);
    let c23: vec2<f32> = df64_sub(df64_mul(g12, g13, zm), df64_mul(g11, g23, zm), zm);
    let c33: vec2<f32> = df64_sub(df64_mul(g11, g22, zm), df64_mul(g12, g12, zm), zm);

    let det: vec2<f32> = df64_add(
        df64_add(df64_mul(g11, c11, zm), df64_mul(g12, c12, zm), zm),
        df64_mul(g13, c13, zm),
        zm,
    );
    let inv_det: vec2<f32> = df64_div(vec2<f32>(1.0, 0.0), det, zm);

    let l1: vec2<f32> = df64_mul(inv_det, df64_add(df64_add(df64_mul(c11, rhs1, zm), df64_mul(c12, rhs2, zm), zm), df64_mul(c13, rhs3, zm), zm), zm);
    let l2: vec2<f32> = df64_mul(inv_det, df64_add(df64_add(df64_mul(c12, rhs1, zm), df64_mul(c22, rhs2, zm), zm), df64_mul(c23, rhs3, zm), zm), zm);
    let l3: vec2<f32> = df64_mul(inv_det, df64_add(df64_add(df64_mul(c13, rhs1, zm), df64_mul(c23, rhs2, zm), zm), df64_mul(c33, rhs3, zm), zm), zm);

    let va: Df64Vec3 = df64v3_add(
        vel.a,
        df64v3_scale(df64v3_add(df64v3_scale(e_ab, l1, zm), df64v3_scale(e_ac, l2, zm), zm), params.inv_m_o, zm),
        zm,
    );
    let vb: Df64Vec3 = df64v3_add(
        vel.b,
        df64v3_scale(df64v3_sub(df64v3_scale(e_bc, l3, zm), df64v3_scale(e_ab, l1, zm), zm), params.inv_m_h, zm),
        zm,
    );
    let vc: Df64Vec3 = df64v3_sub(
        vel.c,
        df64v3_scale(df64v3_add(df64v3_scale(e_ac, l2, zm), df64v3_scale(e_bc, l3, zm), zm), params.inv_m_h, zm),
        zm,
    );
    return MolTriplet(va, vb, vc);
}}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let mol: u32 = gid.x;
    if (mol >= params.num_molecules) {{
        return;
    }}
    let zm: u32 = params.zero_mask;
    let ia: u32 = mol * 3u + 0u;
    let ib: u32 = mol * 3u + 1u;
    let ic: u32 = mol * 3u + 2u;

    let qa: f32 = posq[ia].w;
    let qb: f32 = posq[ib].w;
    let qc: f32 = posq[ic].w;

    let half_dt_o: vec2<f32> = df64_mul(vec2<f32>(0.5, 0.0), df64_mul(params.dt, params.inv_m_o, zm), zm);
    let half_dt_h: vec2<f32> = df64_mul(vec2<f32>(0.5, 0.0), df64_mul(params.dt, params.inv_m_h, zm), zm);

    for (var step: u32 = 0u; step < params.steps_per_dispatch; step = step + 1u) {{
        let r0: MolTriplet = MolTriplet(load_pos(ia), load_pos(ib), load_pos(ic));
        let v0: MolTriplet = MolTriplet(load_vel(ia), load_vel(ib), load_vel(ic));

        let f0_a: Df64Vec3 = spring_force(ia, r0.a, zm);
        let f0_b: Df64Vec3 = spring_force(ib, r0.b, zm);
        let f0_c: Df64Vec3 = spring_force(ic, r0.c, zm);

        let vh_a: Df64Vec3 = df64v3_add(v0.a, df64v3_scale(f0_a, half_dt_o, zm), zm);
        let vh_b: Df64Vec3 = df64v3_add(v0.b, df64v3_scale(f0_b, half_dt_h, zm), zm);
        let vh_c: Df64Vec3 = df64v3_add(v0.c, df64v3_scale(f0_c, half_dt_h, zm), zm);

        let dt_trial: MolTriplet = MolTriplet(
            df64v3_scale(vh_a, params.dt, zm),
            df64v3_scale(vh_b, params.dt, zm),
            df64v3_scale(vh_c, params.dt, zm),
        );

        let dr: MolTriplet = settle_position_deltas(r0, dt_trial, zm);

        let vc_a: Df64Vec3 = df64v3_scale(dr.a, params.inv_dt, zm);
        let vc_b: Df64Vec3 = df64v3_scale(dr.b, params.inv_dt, zm);
        let vc_c: Df64Vec3 = df64v3_scale(dr.c, params.inv_dt, zm);

        let r1: MolTriplet = MolTriplet(
            df64v3_add(r0.a, dr.a, zm),
            df64v3_add(r0.b, dr.b, zm),
            df64v3_add(r0.c, dr.c, zm),
        );

        store_pos(ia, r1.a, qa);
        store_pos(ib, r1.b, qb);
        store_pos(ic, r1.c, qc);

        let r1_reload: MolTriplet = MolTriplet(load_pos(ia), load_pos(ib), load_pos(ic));
        let f1_a: Df64Vec3 = spring_force(ia, r1_reload.a, zm);
        let f1_b: Df64Vec3 = spring_force(ib, r1_reload.b, zm);
        let f1_c: Df64Vec3 = spring_force(ic, r1_reload.c, zm);

        let v_unproj: MolTriplet = MolTriplet(
            df64v3_add(vc_a, df64v3_scale(f1_a, half_dt_o, zm), zm),
            df64v3_add(vc_b, df64v3_scale(f1_b, half_dt_h, zm), zm),
            df64v3_add(vc_c, df64v3_scale(f1_c, half_dt_h, zm), zm),
        );
        let v1: MolTriplet = settle_velocities(r1_reload, v_unproj, zm);
        store_vel(ia, v1.a);
        store_vel(ib, v1.b);
        store_vel(ic, v1.c);
    }}
}}
"#
    )
}

/// Gate 4A: Subgroup reduction & shuffle probe (`wgpu::Features::SUBGROUP` — note that Naga 31
/// gates `@builtin(subgroup_size)`, `subgroupAdd`, and `subgroupShuffleXor` on device capability
/// rather than `enable subgroups;`).
pub fn compose_subgroup_probe_wgsl() -> String {
    r#"
@group(0) @binding(0) var<storage, read> input_u32: array<u32>;
@group(0) @binding(1) var<storage, read> input_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_sg_add_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_sg_xor_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_sg_xor_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_sg_add_f32: array<f32>;

var<workgroup> partial_add_u32: array<u32, 64>;
var<workgroup> partial_add_f32: array<f32, 64>;
var<workgroup> partial_xor_u32: array<u32, 64>;
var<workgroup> partial_xor_f32: array<f32, 64>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let u_val: u32 = input_u32[gid.x];
    let f_val: f32 = input_f32[gid.x];

    // 1. Hardware subgroupAdd reductions (OpGroupNonUniformIAdd & OpGroupNonUniformFAdd)
    let sg_sum_add: u32 = subgroupAdd(u_val);
    let sg_sum_add_f: f32 = subgroupAdd(f_val);

    // 2. Dynamic butterfly reduction via subgroupShuffleXor in uniform control flow (supports SIMD4..SIMD256)
    var xor_u: u32 = u_val;
    var xor_f: f32 = f_val;
    for (var bit: u32 = 0u; bit < 8u; bit = bit + 1u) {
        let step: u32 = 1u << bit;
        let mask: u32 = select(0u, step, step < sg_size);
        let partner_u: u32 = subgroupShuffleXor(xor_u, mask);
        let partner_f: f32 = subgroupShuffleXor(xor_f, mask);
        if (step < sg_size) {
            xor_u = xor_u + partner_u;
            xor_f = xor_f + partner_f;
        }
    }

    let sg_id: u32 = lid.x / sg_size;
    let num_sgs: u32 = 256u / sg_size;
    if (sg_lane == 0u) {
        partial_add_u32[sg_id] = sg_sum_add;
        partial_add_f32[sg_id] = sg_sum_add_f;
        partial_xor_u32[sg_id] = xor_u;
        partial_xor_f32[sg_id] = xor_f;
    }
    workgroupBarrier();

    if (lid.x == 0u) {
        var total_add: u32 = 0u;
        var total_add_f: f32 = 0.0;
        var total_xor_u: u32 = 0u;
        var total_xor_f: f32 = 0.0;
        for (var s: u32 = 0u; s < num_sgs; s = s + 1u) {
            total_add = total_add + partial_add_u32[s];
            total_add_f = total_add_f + partial_add_f32[s];
            total_xor_u = total_xor_u + partial_xor_u32[s];
            total_xor_f = total_xor_f + partial_xor_f32[s];
        }
        out_sg_add_u32[wid.x] = total_add;
        out_sg_add_f32[wid.x] = total_add_f;
        out_sg_xor_u32[wid.x] = total_xor_u;
        out_sg_xor_f32[wid.x] = total_xor_f;
        if (wid.x == 0u) {
            out_meta[0] = sg_size;
            out_meta[1] = num_sgs;
        }
    }
}
"#
    .to_string()
}

/// Gate 4B: Portable `var<workgroup>` shared-memory reduction reference (used both as Gate 4's
/// ground-truth comparison and as the `lavapipe` fallback when `Features::SUBGROUP` is absent).
pub fn compose_workgroup_reduction_wgsl() -> String {
    r#"
@group(0) @binding(0) var<storage, read> input_u32: array<u32>;
@group(0) @binding(1) var<storage, read> input_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_wg_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_wg_f32: array<f32>;

var<workgroup> shared_u32: array<u32, 256>;
var<workgroup> shared_f32: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    shared_u32[lid.x] = input_u32[gid.x];
    shared_f32[lid.x] = input_f32[gid.x];
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (lid.x < stride) {
            shared_u32[lid.x] = shared_u32[lid.x] + shared_u32[lid.x + stride];
            shared_f32[lid.x] = shared_f32[lid.x] + shared_f32[lid.x + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        out_wg_u32[wid.x] = shared_u32[0];
        out_wg_f32[wid.x] = shared_f32[0];
    }
}
"#
    .to_string()
}

/// Gate 5A: Deterministic `2^24`-scaled `atomic<i32>` order-4 B-spline PME charge spreading
/// + device-resident `i32 -> f32` grid conversion.
pub fn compose_pme_charge_spread_wgsl() -> String {
    r#"
struct ChargeSpreadParams {
    num_charges: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    box_x: f32,
    box_y: f32,
    box_z: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> params: ChargeSpreadParams;
@group(0) @binding(1) var<storage, read> posq: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> grid_i32: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> grid_f32: array<f32>;

fn bspline4(u: f32) -> vec4<f32> {
    let one_minus_u: f32 = 1.0 - u;
    let u2: f32 = u * u;
    let u3: f32 = u2 * u;
    let inv6: f32 = 1.0 / 6.0;
    let w0: f32 = inv6 * one_minus_u * one_minus_u * one_minus_u;
    let w1: f32 = inv6 * (4.0 - 6.0 * u2 + 3.0 * u3);
    let w2: f32 = inv6 * (1.0 + 3.0 * u + 3.0 * u2 - 3.0 * u3);
    let w3: f32 = inv6 * u3;
    return vec4<f32>(w0, w1, w2, w3);
}

@compute @workgroup_size(128)
fn spread_charges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= params.num_charges) {
        return;
    }
    let pq: vec4<f32> = posq[idx];
    let q: f32 = pq.w;

    let gx: f32 = (pq.x / params.box_x) * f32(params.nx);
    let gy: f32 = (pq.y / params.box_y) * f32(params.ny);
    let gz: f32 = (pq.z / params.box_z) * f32(params.nz);

    let ix0_f: f32 = floor(gx);
    let iy0_f: f32 = floor(gy);
    let iz0_f: f32 = floor(gz);

    let wx: vec4<f32> = bspline4(gx - ix0_f);
    let wy: vec4<f32> = bspline4(gy - iy0_f);
    let wz: vec4<f32> = bspline4(gz - iz0_f);

    let ix0: i32 = i32(ix0_f);
    let iy0: i32 = i32(iy0_f);
    let iz0: i32 = i32(iz0_f);
    let nx_i: i32 = i32(params.nx);
    let ny_i: i32 = i32(params.ny);
    let nz_i: i32 = i32(params.nz);

    for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
        let ix: u32 = u32(((ix0 + i32(dx)) % nx_i + nx_i) % nx_i);
        let qx: f32 = q * wx[dx];
        for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
            let iy: u32 = u32(((iy0 + i32(dy)) % ny_i + ny_i) % ny_i);
            let qxy: f32 = qx * wy[dy];
            let xy_base: u32 = (ix * params.ny + iy) * params.nz;
            for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
                let iz: u32 = u32(((iz0 + i32(dz)) % nz_i + nz_i) % nz_i);
                let contrib: f32 = qxy * wz[dz];
                let fixed_q: i32 = i32(round(contrib * 16777216.0));
                atomicAdd(&grid_i32[xy_base + iz], fixed_q);
            }
        }
    }
}

@compute @workgroup_size(256)
fn convert_i32_to_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total: u32 = params.nx * params.ny * params.nz;
    let idx: u32 = gid.x;
    if (idx >= total) {
        return;
    }
    let raw: i32 = atomicLoad(&grid_i32[idx]);
    grid_f32[idx] = f32(raw) * (1.0 / 16777216.0);
}
"#
    .to_string()
}

/// Gate 5B: Pure-WGSL Stockham LUT 3D R2C / C2R pencil FFT supporting smooth radices 2, 3, 4, 5, 7.
/// Uses zero GPU `sin()`/`cos()` calls—all stage twiddles and R2C/C2R packing twiddles come from
/// host-precomputed `f64 -> f32` lookup tables.
pub fn compose_stockham_fft_wgsl() -> String {
    r#"
struct FftAxisParams {
    length: u32,       // C2C transform length (Nx=42, Ny=40, or Mz=Nz/2=18)
    num_stages: u32,
    num_pencils: u32,
    direction: i32,    // -1 for forward, +1 for inverse
    dim_x: u32,
    dim_y: u32,
    dim_z_complex: u32, // Nz/2 + 1 = 19
    axis: u32,         // 0 = X C2C, 1 = Y C2C, 2 = Z R2C/C2R
    norm_scale: f32,   // applied at end of C2R
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // Packed per-stage descriptors (up to 8 stages): vec4<u32>(radix, l_sub, q_rem, lut_offset)
    stages: array<vec4<u32>, 8>,
}

@group(0) @binding(0) var<uniform> params: FftAxisParams;
@group(0) @binding(1) var<storage, read> twiddle_lut: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> r2c_lut: array<vec2<f32>>; // W_{2M}^k = (cos(pi*k/M), -sin(pi*k/M))
@group(0) @binding(3) var<storage, read_write> real_grid: array<f32>;
@group(0) @binding(4) var<storage, read_write> complex_grid: array<vec2<f32>>;

var<workgroup> wg_a: array<vec2<f32>, 256>;
var<workgroup> wg_b: array<vec2<f32>, 256>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cmul_conj_b(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

// Multiply by +/- i: dir = -1.0 -> -i*(x+iy) = (y, -x); dir = +1.0 -> +i*(x+iy) = (-y, x)
fn cmul_dir_i(v: vec2<f32>, dir: f32) -> vec2<f32> {
    return vec2<f32>(-dir * v.y, dir * v.x);
}

fn load_stage_input(use_b: u32, idx: u32) -> vec2<f32> {
    if (use_b != 0u) {
        return wg_b[idx];
    }
    return wg_a[idx];
}

fn store_stage_output(to_b: u32, idx: u32, val: vec2<f32>) {
    if (to_b != 0u) {
        wg_b[idx] = val;
    } else {
        wg_a[idx] = val;
    }
}

fn apply_twiddle(val: vec2<f32>, lut_idx: u32, direction: i32) -> vec2<f32> {
    let w: vec2<f32> = twiddle_lut[lut_idx];
    if (direction > 0) {
        return cmul_conj_b(val, w);
    }
    return cmul(val, w);
}

// Exact IEEE-754 f64->f32 butterfly constants (zero GPU SFU trig instructions)
const C3_COS: f32 = -0.5;
const C3_SIN: f32 = 0.8660254037844386;

const C5_C1: f32 = 0.30901699437494745;  // cos(2*pi/5)
const C5_S1: f32 = 0.9510565162951535;   // sin(2*pi/5)
const C5_C2: f32 = -0.8090169943749475;  // cos(4*pi/5)
const C5_S2: f32 = 0.5877852522924731;   // sin(4*pi/5)

const C7_C1: f32 = 0.6234898018587335;   // cos(2*pi/7)
const C7_S1: f32 = 0.7818314824680298;   // sin(2*pi/7)
const C7_C2: f32 = -0.2225209339563144;  // cos(4*pi/7)
const C7_S2: f32 = 0.9749279121818236;   // sin(4*pi/7)
const C7_C3: f32 = -0.9009688679024191;  // cos(6*pi/7)
const C7_S3: f32 = 0.4338837391175581;   // sin(6*pi/7)

fn run_stockham_c2c(tid: u32) -> u32 {
    let dir_i: i32 = params.direction;
    let dir_f: f32 = f32(dir_i);
    var in_b: u32 = 0u;

    for (var s: u32 = 0u; s < params.num_stages; s = s + 1u) {
        let st: vec4<u32> = params.stages[s];
        let radix: u32 = st.x;
        let l_sub: u32 = st.y;
        let q_rem: u32 = st.z;
        let lut_off: u32 = st.w;
        let items: u32 = q_rem * l_sub;
        let out_b: u32 = 1u - in_b;

        if (tid < items) {
            let q: u32 = tid / l_sub;
            let k: u32 = tid - q * l_sub;
            let a0: vec2<f32> = load_stage_input(in_b, q * l_sub + k);

            if (radix == 2u) {
                var a1: vec2<f32> = load_stage_input(in_b, (q_rem + q) * l_sub + k);
                if (k > 0u) {
                    a1 = apply_twiddle(a1, lut_off + k, dir_i);
                }
                store_stage_output(out_b, (q * 2u + 0u) * l_sub + k, a0 + a1);
                store_stage_output(out_b, (q * 2u + 1u) * l_sub + k, a0 - a1);
            } else if (radix == 3u) {
                var a1: vec2<f32> = load_stage_input(in_b, (q_rem + q) * l_sub + k);
                var a2: vec2<f32> = load_stage_input(in_b, (2u * q_rem + q) * l_sub + k);
                if (k > 0u) {
                    a1 = apply_twiddle(a1, lut_off + k, dir_i);
                    a2 = apply_twiddle(a2, lut_off + l_sub + k, dir_i);
                }
                let s12: vec2<f32> = a1 + a2;
                let d12: vec2<f32> = cmul_dir_i(a1 - a2, dir_f * C3_SIN);
                let center: vec2<f32> = a0 + C3_COS * s12;
                store_stage_output(out_b, (q * 3u + 0u) * l_sub + k, a0 + s12);
                store_stage_output(out_b, (q * 3u + 1u) * l_sub + k, center + d12);
                store_stage_output(out_b, (q * 3u + 2u) * l_sub + k, center - d12);
            } else if (radix == 4u) {
                var a1: vec2<f32> = load_stage_input(in_b, (q_rem + q) * l_sub + k);
                var a2: vec2<f32> = load_stage_input(in_b, (2u * q_rem + q) * l_sub + k);
                var a3: vec2<f32> = load_stage_input(in_b, (3u * q_rem + q) * l_sub + k);
                if (k > 0u) {
                    a1 = apply_twiddle(a1, lut_off + k, dir_i);
                    a2 = apply_twiddle(a2, lut_off + l_sub + k, dir_i);
                    a3 = apply_twiddle(a3, lut_off + 2u * l_sub + k, dir_i);
                }
                let t0: vec2<f32> = a0 + a2;
                let t1: vec2<f32> = a0 - a2;
                let t2: vec2<f32> = a1 + a3;
                let t3: vec2<f32> = cmul_dir_i(a1 - a3, dir_f);
                store_stage_output(out_b, (q * 4u + 0u) * l_sub + k, t0 + t2);
                store_stage_output(out_b, (q * 4u + 1u) * l_sub + k, t1 + t3);
                store_stage_output(out_b, (q * 4u + 2u) * l_sub + k, t0 - t2);
                store_stage_output(out_b, (q * 4u + 3u) * l_sub + k, t1 - t3);
            } else if (radix == 5u) {
                var a1: vec2<f32> = load_stage_input(in_b, (q_rem + q) * l_sub + k);
                var a2: vec2<f32> = load_stage_input(in_b, (2u * q_rem + q) * l_sub + k);
                var a3: vec2<f32> = load_stage_input(in_b, (3u * q_rem + q) * l_sub + k);
                var a4: vec2<f32> = load_stage_input(in_b, (4u * q_rem + q) * l_sub + k);
                if (k > 0u) {
                    a1 = apply_twiddle(a1, lut_off + k, dir_i);
                    a2 = apply_twiddle(a2, lut_off + l_sub + k, dir_i);
                    a3 = apply_twiddle(a3, lut_off + 2u * l_sub + k, dir_i);
                    a4 = apply_twiddle(a4, lut_off + 3u * l_sub + k, dir_i);
                }
                let s1: vec2<f32> = a1 + a4;
                let s2: vec2<f32> = a2 + a3;
                let d1: vec2<f32> = a1 - a4;
                let d2: vec2<f32> = a2 - a3;

                let r1: vec2<f32> = a0 + C5_C1 * s1 + C5_C2 * s2;
                let r2: vec2<f32> = a0 + C5_C2 * s1 + C5_C1 * s2;
                let i1: vec2<f32> = cmul_dir_i(C5_S1 * d1 + C5_S2 * d2, dir_f);
                let i2: vec2<f32> = cmul_dir_i(C5_S2 * d1 - C5_S1 * d2, dir_f);

                store_stage_output(out_b, (q * 5u + 0u) * l_sub + k, a0 + s1 + s2);
                store_stage_output(out_b, (q * 5u + 1u) * l_sub + k, r1 + i1);
                store_stage_output(out_b, (q * 5u + 2u) * l_sub + k, r2 + i2);
                store_stage_output(out_b, (q * 5u + 3u) * l_sub + k, r2 - i2);
                store_stage_output(out_b, (q * 5u + 4u) * l_sub + k, r1 - i1);
            } else {
                // Radix 7
                var a1: vec2<f32> = load_stage_input(in_b, (q_rem + q) * l_sub + k);
                var a2: vec2<f32> = load_stage_input(in_b, (2u * q_rem + q) * l_sub + k);
                var a3: vec2<f32> = load_stage_input(in_b, (3u * q_rem + q) * l_sub + k);
                var a4: vec2<f32> = load_stage_input(in_b, (4u * q_rem + q) * l_sub + k);
                var a5: vec2<f32> = load_stage_input(in_b, (5u * q_rem + q) * l_sub + k);
                var a6: vec2<f32> = load_stage_input(in_b, (6u * q_rem + q) * l_sub + k);
                if (k > 0u) {
                    a1 = apply_twiddle(a1, lut_off + k, dir_i);
                    a2 = apply_twiddle(a2, lut_off + l_sub + k, dir_i);
                    a3 = apply_twiddle(a3, lut_off + 2u * l_sub + k, dir_i);
                    a4 = apply_twiddle(a4, lut_off + 3u * l_sub + k, dir_i);
                    a5 = apply_twiddle(a5, lut_off + 4u * l_sub + k, dir_i);
                    a6 = apply_twiddle(a6, lut_off + 5u * l_sub + k, dir_i);
                }
                let s1: vec2<f32> = a1 + a6;
                let s2: vec2<f32> = a2 + a5;
                let s3: vec2<f32> = a3 + a4;
                let d1: vec2<f32> = a1 - a6;
                let d2: vec2<f32> = a2 - a5;
                let d3: vec2<f32> = a3 - a4;

                let r1: vec2<f32> = a0 + C7_C1 * s1 + C7_C2 * s2 + C7_C3 * s3;
                let r2: vec2<f32> = a0 + C7_C2 * s1 + C7_C3 * s2 + C7_C1 * s3;
                let r3: vec2<f32> = a0 + C7_C3 * s1 + C7_C1 * s2 + C7_C2 * s3;

                let i1: vec2<f32> = cmul_dir_i(C7_S1 * d1 + C7_S2 * d2 + C7_S3 * d3, dir_f);
                let i2: vec2<f32> = cmul_dir_i(C7_S2 * d1 - C7_S3 * d2 - C7_S1 * d3, dir_f);
                let i3: vec2<f32> = cmul_dir_i(C7_S3 * d1 - C7_S1 * d2 + C7_S2 * d3, dir_f);

                store_stage_output(out_b, (q * 7u + 0u) * l_sub + k, a0 + s1 + s2 + s3);
                store_stage_output(out_b, (q * 7u + 1u) * l_sub + k, r1 + i1);
                store_stage_output(out_b, (q * 7u + 2u) * l_sub + k, r2 + i2);
                store_stage_output(out_b, (q * 7u + 3u) * l_sub + k, r3 + i3);
                store_stage_output(out_b, (q * 7u + 4u) * l_sub + k, r3 - i3);
                store_stage_output(out_b, (q * 7u + 5u) * l_sub + k, r2 - i2);
                store_stage_output(out_b, (q * 7u + 6u) * l_sub + k, r1 - i1);
            }
        }
        workgroupBarrier();
        in_b = out_b;
    }
    return in_b;
}

@compute @workgroup_size(64)
fn fft_r2c_z(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let pencil: u32 = wid.x;
    let m: u32 = params.length; // Nz / 2 = 18
    let tid: u32 = lid.x;
    let real_base: u32 = pencil * (2u * m);

    if (tid < m) {
        wg_a[tid] = vec2<f32>(real_grid[real_base + 2u * tid], real_grid[real_base + 2u * tid + 1u]);
    }
    workgroupBarrier();

    let final_b: u32 = run_stockham_c2c(tid);

    let out_base: u32 = pencil * params.dim_z_complex;
    if (tid == 0u) {
        let z0: vec2<f32> = load_stage_input(final_b, 0u);
        complex_grid[out_base + 0u] = vec2<f32>(z0.x + z0.y, 0.0);
        complex_grid[out_base + m] = vec2<f32>(z0.x - z0.y, 0.0);
    } else if (tid < m) {
        let zk: vec2<f32> = load_stage_input(final_b, tid);
        let zmk: vec2<f32> = load_stage_input(final_b, m - tid);
        let zmk_conj: vec2<f32> = vec2<f32>(zmk.x, -zmk.y);
        let ek: vec2<f32> = 0.5 * (zk + zmk_conj);
        let diff: vec2<f32> = zk - zmk_conj;
        // -i/2 * diff = 0.5 * (diff.y, -diff.x)
        let ok: vec2<f32> = 0.5 * vec2<f32>(diff.y, -diff.x);
        let wk: vec2<f32> = r2c_lut[tid];
        complex_grid[out_base + tid] = ek + cmul(wk, ok);
    }
}

@compute @workgroup_size(64)
fn fft_c2c_pencil(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let pencil: u32 = wid.x;
    let n: u32 = params.length;
    let tid: u32 = lid.x;
    let zc: u32 = params.dim_z_complex;

    if (tid < n) {
        var g_idx: u32 = 0u;
        if (params.axis == 1u) {
            // Y-pencil for fixed (ix, iz_c)
            let ix: u32 = pencil / zc;
            let iz: u32 = pencil - ix * zc;
            g_idx = (ix * params.dim_y + tid) * zc + iz;
        } else {
            // X-pencil for fixed (iy, iz_c)
            let iy: u32 = pencil / zc;
            let iz: u32 = pencil - iy * zc;
            g_idx = (tid * params.dim_y + iy) * zc + iz;
        }
        wg_a[tid] = complex_grid[g_idx];
    }
    workgroupBarrier();

    let final_b: u32 = run_stockham_c2c(tid);

    if (tid < n) {
        var g_idx: u32 = 0u;
        if (params.axis == 1u) {
            let ix: u32 = pencil / zc;
            let iz: u32 = pencil - ix * zc;
            g_idx = (ix * params.dim_y + tid) * zc + iz;
        } else {
            let iy: u32 = pencil / zc;
            let iz: u32 = pencil - iy * zc;
            g_idx = (tid * params.dim_y + iy) * zc + iz;
        }
        complex_grid[g_idx] = load_stage_input(final_b, tid);
    }
}

@compute @workgroup_size(64)
fn fft_c2r_z(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let pencil: u32 = wid.x;
    let m: u32 = params.length; // Nz / 2 = 18
    let tid: u32 = lid.x;
    let in_base: u32 = pencil * params.dim_z_complex;

    if (tid < m) {
        let xk: vec2<f32> = complex_grid[in_base + tid];
        let xmk: vec2<f32> = complex_grid[in_base + (m - tid)];
        let xmk_conj: vec2<f32> = vec2<f32>(xmk.x, -xmk.y);
        let ek: vec2<f32> = 0.5 * (xk + xmk_conj);
        let diff: vec2<f32> = 0.5 * (xk - xmk_conj);
        let ok: vec2<f32> = cmul_conj_b(diff, r2c_lut[tid]);
        // Z[k] = E_k + i * O_k = (E_k.x - O_k.y, E_k.y + O_k.x)
        wg_a[tid] = vec2<f32>(ek.x - ok.y, ek.y + ok.x);
    }
    workgroupBarrier();

    let final_b: u32 = run_stockham_c2c(tid);

    let out_base: u32 = pencil * (2u * m);
    if (tid < m) {
        let zn: vec2<f32> = load_stage_input(final_b, tid) * params.norm_scale;
        real_grid[out_base + 2u * tid] = zn.x;
        real_grid[out_base + 2u * tid + 1u] = zn.y;
    }
}
"#
    .to_string()
}

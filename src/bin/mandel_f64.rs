use wgpu_mandelbrot::FractalBackend;

fn split_f64(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    (hi, lo)
}

const COMPUTE_SHADER: &str = r#"
struct Params {                                     
    width: u32, height: u32, bytes_per_row: u32,                             
    zoom_hi: f32, zoom_lo: f32, center_x_hi: f32, center_x_lo: f32, center_y_hi: f32, center_y_lo: f32,                                  
    _pad1: f32, _pad2: f32, _pad3: f32,                                     
}
@group(0) @binding(0) var<storage, read_write> pixels: array<u32>; 
@group(0) @binding(1) var<uniform> params: Params;                 

fn ds_normalize(a: vec2<f32>) -> vec2<f32> {
    let s = a.x + a.y; let e = a.y - (s - a.x); return vec2<f32>(s, e);
}
fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = a.x + b.x; let v = s - a.x; let e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;
    return ds_normalize(vec2<f32>(s, e));
}
fn ds_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = a.x - b.x; let v = s - a.x; let e = (a.x - (s - v)) - (b.x + v) + a.y - b.y;
    return ds_normalize(vec2<f32>(s, e));
}
fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let hi = a.x * b.x; let lo = fma(a.x, b.x, -hi) + a.x * b.y + a.y * b.x;
    return ds_normalize(vec2<f32>(hi, lo));
}
fn ds_sqr(a: vec2<f32>) -> vec2<f32> {
    let hi = a.x * a.x; let lo = fma(a.x, a.x, -hi) + (a.x * a.y) * 2.0;
    return ds_normalize(vec2<f32>(hi, lo));
}

fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

@compute @workgroup_size(16, 16) 
fn compute_main(@builtin(global_invocation_id) id: vec3<u32>) { 
    if (id.x >= params.width || id.y >= params.height) { return; }

    let aspect = f32(params.width) / f32(params.height);
    let uv_x = (f32(id.x) / f32(params.width) - 0.5) * aspect;
    let uv_y = (f32(id.y) / f32(params.height) - 0.5);

    let zoom = vec2<f32>(params.zoom_hi, params.zoom_lo);
    let center_x = vec2<f32>(params.center_x_hi, params.center_x_lo);
    let center_y = vec2<f32>(params.center_y_hi, params.center_y_lo);

    let x = ds_add(center_x, ds_mul(vec2<f32>(uv_x, 0.0), zoom));
    let y = ds_add(center_y, ds_mul(vec2<f32>(uv_y, 0.0), zoom));

    var zx = vec2<f32>(0.0, 0.0); var zy = vec2<f32>(0.0, 0.0); var iteration = 0u; let max_iteration = 10000u; 

    while (zx.x * zx.x + zy.x * zy.x < 256.0 && iteration < max_iteration) { 
        let zx_sqr = ds_sqr(zx); let zy_sqr = ds_sqr(zy);
        let diff = ds_sub(zx_sqr, zy_sqr);
        let temp = ds_add(diff, x); 
        let zxzy = ds_mul(zx, zy); let two_zxzy = zxzy * 2.0; 
        zy = ds_add(two_zxzy, y); 
        zx = temp; iteration += 1u; 
    }

    var color_out = 0u;
    if (iteration < max_iteration) {
        let z_sq = zx.x * zx.x + zy.x * zy.x;
        let smooth_iter = f32(iteration) + 1.0 - log2(log2(z_sq) * 0.5);
        let hue = fract(smooth_iter * 0.05); 
        let rgb_float = hsv_to_rgb(vec3<f32>(hue, 0.8, 1.0)); 
        let red = u32(rgb_float.r * 255.0); let green = u32(rgb_float.g * 255.0); let blue = u32(rgb_float.b * 255.0);
        color_out = (red << 16u) | (green << 8u) | blue;
    } 
    let index = id.y * (params.bytes_per_row / 4u) + id.x; 
    pixels[index] = color_out; 
}
"#;

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms64 {
    width: u32, height: u32, bytes_per_row: u32,
    zoom_hi: f32, zoom_lo: f32,
    center_x_hi: f32, center_x_lo: f32,
    center_y_hi: f32, center_y_lo: f32,
    _pad1: u32, _pad2: u32, _pad3: u32,
}

pub struct Mandel64Backend;

impl FractalBackend for Mandel64Backend {
    type UniformData = Uniforms64;

    fn window_title(&self) -> &'static str { "Mandelbrot Set (f64 Emulation)" }
    fn compute_shader(&self) -> &'static str { COMPUTE_SHADER }

    fn build_uniforms(&self, width: u32, height: u32, bytes_per_row: u32, zoom: f64, center_x: f64, center_y: f64) -> Self::UniformData {
        let (z_hi, z_lo) = split_f64(zoom);
        let (cx_hi, cx_lo) = split_f64(center_x);
        let (cy_hi, cy_lo) = split_f64(center_y);

        Uniforms64 {
            width, height, bytes_per_row,
            zoom_hi: z_hi, zoom_lo: z_lo,
            center_x_hi: cx_hi, center_x_lo: cx_lo,
            center_y_hi: cy_hi, center_y_lo: cy_lo,
            _pad1: 0, _pad2: 0, _pad3: 0,
        }
    }
}

fn main() {
    wgpu_mandelbrot::run_app(|| Mandel64Backend);
}
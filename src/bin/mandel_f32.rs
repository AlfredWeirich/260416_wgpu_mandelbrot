use wgpu_mandelbrot::FractalBackend;

const COMPUTE_SHADER: &str = r#"
struct Params {                                     
    width: u32, height: u32, bytes_per_row: u32,                             
    zoom: f32, center_x: f32, center_y: f32, _pad1: u32, _pad2: u32,                                     
}
@group(0) @binding(0) var<storage, read_write> pixels: array<u32>; 
@group(0) @binding(1) var<uniform> params: Params;                 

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

    let x = params.center_x + uv_x * params.zoom;
    let y = params.center_y + uv_y * params.zoom;

    var zx = 0.0; var zy = 0.0; var iteration = 0u; let max_iteration = 1000u; 

    while (zx * zx + zy * zy < 512.0 && iteration < max_iteration) { 
        let temp = zx * zx - zy * zy + x; 
        zy = 2.0 * zx * zy + y; zx = temp; iteration += 1u; 
    }

    var color_out = 0u;
    if (iteration < max_iteration) {
        let z_sq = zx * zx + zy * zy;
        let smooth_iter = f32(iteration) + 1.0 - log2(log2(z_sq) * 0.5);
        let hue = fract(smooth_iter * 0.05); 
        let rgb_float = hsv_to_rgb(vec3<f32>(hue, 0.8, 1.0)); 
        let red = u32(rgb_float.r * 255.0);
        let green = u32(rgb_float.g * 255.0);
        let blue = u32(rgb_float.b * 255.0);
        color_out = (red << 16u) | (green << 8u) | blue;
    } 
    let index = id.y * (params.bytes_per_row / 4u) + id.x; 
    pixels[index] = color_out; 
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms32 {
    width: u32, height: u32, bytes_per_row: u32,
    zoom: f32, center_x: f32, center_y: f32,
    _pad1: u32, _pad2: u32,
}

pub struct Mandel32Backend;

impl FractalBackend for Mandel32Backend {
    type UniformData = Uniforms32;

    fn window_title(&self) -> &'static str { "Mandelbrot Set (f32)" }
    fn compute_shader(&self) -> &'static str { COMPUTE_SHADER }

    fn build_uniforms(&self, width: u32, height: u32, bytes_per_row: u32, zoom: f64, center_x: f64, center_y: f64) -> Self::UniformData {
        Uniforms32 {
            width, height, bytes_per_row,
            zoom: zoom as f32,
            center_x: center_x as f32,
            center_y: center_y as f32,
            _pad1: 0, _pad2: 0,
        }
    }
}

fn main() {
    wgpu_mandelbrot::run_app(|| Mandel32Backend);
}
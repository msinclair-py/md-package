//! Zero-proc-macro JSON and Markdown formatting for `gpu-smoke-check`.

#[derive(Debug, Clone)]
pub struct DiscoveredAdapterSummary {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub shader_int64: bool,
    pub shader_int64_atomic_all_ops: bool,
    pub shader_int64_atomic_min_max: bool,
    pub shader_float32_atomic: bool,
    pub shader_f64: bool,
    pub subgroup: bool,
}

#[derive(Debug, Clone)]
pub struct GateResult {
    pub id: u32,
    pub name: String,
    pub passed: bool,
    pub duration_ms: f64,
    pub summary: String,
    pub metrics: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct AdapterSmokeReport {
    pub adapter: DiscoveredAdapterSummary,
    pub target_role: String,
    pub overall_passed: bool,
    pub gates: Vec<GateResult>,
}

#[derive(Debug, Clone)]
pub struct FullSmokeReport {
    pub host_os: String,
    pub host_arch: String,
    pub hostname: String,
    pub wgpu_version: &'static str,
    pub discovered_adapters: Vec<DiscoveredAdapterSummary>,
    pub evaluated_adapters: Vec<AdapterSmokeReport>,
    pub all_passed: bool,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_adapter_json(a: &DiscoveredAdapterSummary, indent: &str) -> String {
    format!(
        "{indent}{{\n\
        {indent}  \"name\": {},\n\
        {indent}  \"vendor_id\": \"0x{:04x}\",\n\
        {indent}  \"device_id\": \"0x{:04x}\",\n\
        {indent}  \"device_type\": {},\n\
        {indent}  \"backend\": {},\n\
        {indent}  \"driver\": {},\n\
        {indent}  \"driver_info\": {},\n\
        {indent}  \"min_subgroup_size\": {},\n\
        {indent}  \"max_subgroup_size\": {},\n\
        {indent}  \"features\": {{\n\
        {indent}    \"SHADER_INT64\": {},\n\
        {indent}    \"SHADER_INT64_ATOMIC_ALL_OPS\": {},\n\
        {indent}    \"SHADER_INT64_ATOMIC_MIN_MAX\": {},\n\
        {indent}    \"SHADER_FLOAT32_ATOMIC\": {},\n\
        {indent}    \"SHADER_F64\": {},\n\
        {indent}    \"SUBGROUP\": {}\n\
        {indent}  }}\n\
        {indent}}}",
        json_escape(&a.name),
        a.vendor_id,
        a.device_id,
        json_escape(&a.device_type),
        json_escape(&a.backend),
        json_escape(&a.driver),
        json_escape(&a.driver_info),
        a.min_subgroup_size,
        a.max_subgroup_size,
        a.shader_int64,
        a.shader_int64_atomic_all_ops,
        a.shader_int64_atomic_min_max,
        a.shader_float32_atomic,
        a.shader_f64,
        a.subgroup,
    )
}

impl FullSmokeReport {
    pub fn to_json(&self) -> String {
        let discovered: Vec<String> = self
            .discovered_adapters
            .iter()
            .map(|a| format_adapter_json(a, "    "))
            .collect();

        let evaluated: Vec<String> = self
            .evaluated_adapters
            .iter()
            .map(|rep| {
                let gates_json: Vec<String> = rep
                    .gates
                    .iter()
                    .map(|g| {
                        let metrics_json: Vec<String> = g
                            .metrics
                            .iter()
                            .map(|(k, v)| {
                                format!("          {}: {}", json_escape(k), json_escape(v))
                            })
                            .collect();
                        format!(
                            "        {{\n\
                            \x20         \"id\": {},\n\
                            \x20         \"name\": {},\n\
                            \x20         \"passed\": {},\n\
                            \x20         \"duration_ms\": {:.3},\n\
                            \x20         \"summary\": {},\n\
                            \x20         \"metrics\": {{\n{}\n          }}\n\
                            \x20       }}",
                            g.id,
                            json_escape(&g.name),
                            g.passed,
                            g.duration_ms,
                            json_escape(&g.summary),
                            metrics_json.join(",\n"),
                        )
                    })
                    .collect();
                format!(
                    "    {{\n\
                    \x20     \"target_role\": {},\n\
                    \x20     \"overall_passed\": {},\n\
                    \x20     \"adapter\": {},\n\
                    \x20     \"gates\": [\n{}\n      ]\n\
                    \x20   }}",
                    json_escape(&rep.target_role),
                    rep.overall_passed,
                    format_adapter_json(&rep.adapter, "      ").trim_start(),
                    gates_json.join(",\n"),
                )
            })
            .collect();

        format!(
            "{{\n\
            \x20 \"host\": {{\n\
            \x20   \"os\": {},\n\
            \x20   \"arch\": {},\n\
            \x20   \"hostname\": {},\n\
            \x20   \"wgpu_version\": {}\n\
            \x20 }},\n\
            \x20 \"all_passed\": {},\n\
            \x20 \"discovered_adapters\": [\n{}\n  ],\n\
            \x20 \"evaluated_adapters\": [\n{}\n  ]\n\
            }}\n",
            json_escape(&self.host_os),
            json_escape(&self.host_arch),
            json_escape(&self.hostname),
            json_escape(self.wgpu_version),
            self.all_passed,
            discovered.join(",\n"),
            evaluated.join(",\n"),
        )
    }

    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        let verdict = if self.all_passed { "PASS" } else { "FAIL" };
        md.push_str(&format!(
            "# `gpu-smoke-check` Report (`{verdict}`)\n\n\
            - **Host**: `{}` (`{}/{}`)\n\
            - **`wgpu` version**: `{}`\n\
            - **Discovered adapters**: {}\n\n",
            self.hostname,
            self.host_os,
            self.host_arch,
            self.wgpu_version,
            self.discovered_adapters.len()
        ));

        for rep in &self.evaluated_adapters {
            let a = &rep.adapter;
            let badge = if rep.overall_passed { "PASS" } else { "FAIL" };
            md.push_str(&format!(
                "## {} — `{}` (`{}`, `{}`)\n\n\
                - **Role**: `{}` | **Device**: `0x{:04x}:0x{:04x}` (`{}`)\n\
                - **Driver**: `{}` (`{}`)\n\
                - **Subgroup limits**: `min_subgroup_size = {}`, `max_subgroup_size = {}`\n\
                - **Features**: `SHADER_INT64={}`, `SHADER_INT64_ATOMIC_ALL_OPS={}`, `SUBGROUP={}`, `SHADER_FLOAT32_ATOMIC={}`, `SHADER_F64={}`\n\n\
                | Gate | Check | Verdict | Time (ms) | Summary |\n\
                | :--- | :--- | :---: | ---: | :--- |\n",
                badge,
                a.name,
                a.backend,
                a.device_type,
                rep.target_role,
                a.vendor_id,
                a.device_id,
                a.device_type,
                a.driver,
                a.driver_info,
                a.min_subgroup_size,
                a.max_subgroup_size,
                a.shader_int64,
                a.shader_int64_atomic_all_ops,
                a.subgroup,
                a.shader_float32_atomic,
                a.shader_f64,
            ));
            for g in &rep.gates {
                let g_badge = if g.passed { "PASS" } else { "FAIL" };
                md.push_str(&format!(
                    "| {} | **{}** | `{}` | {:.2} | {} |\n",
                    g.id, g.name, g_badge, g.duration_ms, g.summary
                ));
            }
            md.push('\n');
        }
        md
    }
}

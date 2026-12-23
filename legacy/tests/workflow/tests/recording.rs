//! Small actual engine/recording round trip; no campaign or baseline generation.
use scientific_workflow::{
    RunHandle,
    client::Outcome,
    persistence::{JsonPayloadDecoderRegistry, StoredStateSeriesReader},
};
use serde_json::{Value, json};
use std::{
    fs,
    process::Command,
    time::{Duration, Instant},
};

#[test]
fn records_sampled_physical_reductions_and_owned_native_tensor_values() {
    for policy in ["auto", "isolated"] {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("input");
        fs::create_dir_all(input.join("wf_configs")).unwrap();
        let study = json!({"workflow_schema":2,"phases":{"simulate":{"max_concurrency":2,"tasks":[
            {"simulation":"physical-observations","resources":{"threads":1},"run_until":{"iteration":3},"record":{"velocities":{"every_iterations":2},"kinetic":{"every_iterations":2},"ising":{"every_iterations":2}},"timeout_ms":15000},
            {"simulation":"physical-observations","resources":{"threads":1},"run_until":{"iteration":3},"record":{"velocities":{"every_iterations":2},"kinetic":{"every_iterations":2},"ising":{"every_iterations":2}},"timeout_ms":15000}
        ]}}});
        let runtime = json!({"threads":2,"compute":{"mode":policy},"interface":"headless",
            "persistence":{"chunk_target_mb":1,"queue_capacity_mb":2},
            "storage":{"backend":"filesystem","root":directory.path().join("results")},
            "workspace":{"root":directory.path().join("work"),"max_bytes":2_000_000_000_u64}});
        for (name, value) in [
            ("study", study),
            ("runtime", runtime),
            ("parameters", json!({"physical-observations":{}})),
        ] {
            fs::write(
                input.join(format!("wf_configs/{name}.json")),
                serde_json::to_vec(&value).unwrap(),
            )
            .unwrap();
        }
        let output = Command::new(env!("CARGO_BIN_EXE_physics-workflow"))
            .arg("--workflow-start")
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let handle: RunHandle = serde_json::from_slice(&output.stdout).unwrap();
        let deadline = Instant::now() + Duration::from_secs(45);
        loop {
            let status = handle.client().and_then(|client| client.status());
            let status = status.unwrap_or_else(|_| {
                serde_json::from_slice(
                    &fs::read(handle.workspace.join("records/status.json")).unwrap(),
                )
                .unwrap()
            });
            if status.outcome.terminal() {
                assert_eq!(status.outcome, Outcome::Completed, "{status:?}");
                break;
            }
            if Instant::now() >= deadline {
                let _ = handle.client().and_then(|client| client.cancel());
                panic!("physical observation fixture exceeded its deadline");
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let archive = scientific_workflow::open_run(&handle.storage, &handle.run_id).unwrap();
        let prefixes = archive
            .manifest()
            .artifacts
            .keys()
            .filter_map(|key| key.strip_suffix("/metadata.json").map(str::to_owned))
            .collect::<Vec<_>>();
        assert_eq!(prefixes.len(), 2);
        for prefix in prefixes {
            let artifacts =
                scientific_workflow::artifact::ArtifactSet::new(archive.clone(), prefix).unwrap();
            let metadata: Value =
                serde_json::from_reader(artifacts.reader("metadata.json").unwrap()).unwrap();
            assert_eq!(
                metadata["user_metadata"]["workflow"]["compute"]["resource"],
                "backend_managed_native_cpu"
            );
            let decoders = JsonPayloadDecoderRegistry::new()
                .with_json_field::<Vec<f32>>("velocities")
                .unwrap()
                .with_json_field::<f32>("kinetic")
                .unwrap()
                .with_json_field::<i128>("ising")
                .unwrap();
            let reader = StoredStateSeriesReader::from_artifacts(artifacts, decoders).unwrap();
            for observable in ["velocities", "kinetic", "ising"] {
                let states = reader.read_stream_as_state_series(observable).unwrap();
                assert_eq!(
                    states
                        .iter()
                        .map(|state| state.time().iteration())
                        .collect::<Vec<_>>(),
                    [0, 2, 3]
                );
                for state in states.iter() {
                    let step = state.time().iteration() as f32;
                    match observable {
                        "velocities" => assert_eq!(
                            state.payload::<Vec<f32>>(observable).unwrap(),
                            &[2.0 + step, 4.0 + step]
                        ),
                        "kinetic" => assert_eq!(
                            *state.payload::<f32>(observable).unwrap(),
                            0.5 * (2.0 + step).powi(2) + (4.0 + step).powi(2)
                        ),
                        _ => assert_eq!(*state.payload::<i128>(observable).unwrap(), -1),
                    }
                }
            }
        }
    }
}

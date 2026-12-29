// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.sample

import android.app.Activity
import android.os.Bundle
import android.widget.TextView
import com.freesilicon.freesched.FreeSchedSession
import com.freesilicon.freesched.policy.ReferenceModelManifest
import com.freesilicon.freesched.policy.SchedulingPolicy

/**
 * Minimal external-consumer verification app compiled strictly against the published
 * freesched-sdk AAR binary (zero llama.cpp, zero FreePVR ICD, zero internal sources).
 */
class SampleActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val abi = FreeSchedSession.abiVersion()
        val auto = SchedulingPolicy.selectAutoBackend("Pixel 11 Pro XL", ReferenceModelManifest.QWEN3_4B_ID)
        setContentView(
            TextView(this).apply {
                text = "FreeSched SDK ABI=$abi auto=${auto.selectedBackend.wireId} (${auto.reason})"
            },
        )
    }
}

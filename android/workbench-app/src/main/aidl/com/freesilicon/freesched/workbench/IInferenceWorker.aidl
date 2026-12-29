// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench;

import android.os.ParcelFileDescriptor;

interface IInferenceWorker {
    String runInferenceLeg(in ParcelFileDescriptor modelPfd, String requestJson);
    String runNegativeBridgeTest(String testKind, String explicitPath);
    void terminateSelf();
}

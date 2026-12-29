// Asks the admission server for the size of a new job, then reports that the job ended.
//
// Start the recommendation service, then the server:
//
//	python -m admission_policies.server --policy alpha-fair-thr-resize \
//	  --num-nodes 16 --node-gpus 8 --vc-queues --recommender-url http://127.0.0.1:8765
//
// Then run this file:
//
//	go run alpha_fair_client.go
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"
)

type Training struct {
	ModelName       string `json:"model_name"`
	Method          string `json:"method"`
	TokensPerSample int    `json:"tokens_per_sample"`
	BatchSize       int    `json:"batch_size"`
}

type Job struct {
	JobID    string    `json:"job_id"`
	GPUs     int       `json:"gpus"`
	Nodes    int       `json:"nodes"`
	VC       string    `json:"vc"`
	Training *Training `json:"training,omitempty"` // without it, the job keeps its size
}

type PendingJob struct {
	JobID   string  `json:"job_id"`
	GPUs    int     `json:"gpus"` // the size it was given, not the one it asked for
	SubmitS float64 `json:"submit_s"`
	VC      string  `json:"vc"`
}

type RunningJob struct {
	JobID string `json:"job_id"`
	GPUs  int    `json:"gpus"`
	VC    string `json:"vc"`
}

type AdmitRequest struct {
	NowS    float64      `json:"now_s"` // same clock as every submit_s
	Job     Job          `json:"job"`
	Pending []PendingJob `json:"pending"` // in queue order, without the new job
	Running []RunningJob `json:"running"`
	MaxGPUs *int         `json:"max_gpus,omitempty"` // quota of the job's VC
	Policy  string       `json:"policy,omitempty"`   // replaces the --policy of the server for this job
	// true: a resized job gets the fewest nodes that fit. false: it keeps the nodes it asked for
	ResizeNodes bool `json:"resize_nodes,omitempty"`
}

type AdmitResponse struct {
	JobID   string `json:"job_id"`
	GPUs    int    `json:"gpus"`
	Nodes   int    `json:"nodes"`
	Resized bool   `json:"resized"`
	Reason  string `json:"reason"`
}

type FinishedRequest struct {
	JobID     string   `json:"job_id"`
	DurationS *float64 `json:"duration_s"` // nil for a job that never started
}

type AdmissionClient struct {
	URL  string
	HTTP *http.Client
}

func (c *AdmissionClient) post(path string, body, answer any) error {
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	resp, err := c.HTTP.Post(c.URL+path, "application/json", bytes.NewReader(data))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("%s: %s: %s", path, resp.Status, msg)
	}
	return json.NewDecoder(resp.Body).Decode(answer)
}

// Admit returns the size to start the job with. If the server fails, the job keeps its own size.
func (c *AdmissionClient) Admit(req AdmitRequest) AdmitResponse {
	// JSON null is rejected, so send empty lists
	if req.Pending == nil {
		req.Pending = []PendingJob{}
	}
	if req.Running == nil {
		req.Running = []RunningJob{}
	}
	var answer AdmitResponse
	if err := c.post("/jobs/admit", req, &answer); err != nil {
		log.Printf("admission failed, job %s keeps its size: %v", req.Job.JobID, err)
		return AdmitResponse{JobID: req.Job.JobID, GPUs: req.Job.GPUs, Nodes: req.Job.Nodes, Reason: "admission-error"}
	}
	return answer
}

// Finished reports a job that ended. Alpha-fair uses the mean of these durations.
func (c *AdmissionClient) Finished(jobID string, duration *float64) error {
	var answer struct {
		Known bool `json:"known"`
	}
	return c.post("/jobs/finished", FinishedRequest{jobID, duration}, &answer)
}

func main() {
	client := &AdmissionClient{
		URL:  "http://127.0.0.1:8766",
		HTTP: &http.Client{Timeout: 150 * time.Second}, // above the server's 120 s limit for the recommendation service
	}
	quota := 64

	size := client.Admit(AdmitRequest{
		NowS: 120,
		Job: Job{
			JobID: "job-7", GPUs: 16, Nodes: 2, VC: "research",
			Training: &Training{"granite-3.1-8b-instruct", "full", 2048, 8},
		},
		Pending: []PendingJob{{JobID: "job-5", GPUs: 4, SubmitS: 30, VC: "research"}},
		Running: []RunningJob{{JobID: "job-1", GPUs: 32, VC: "research"}},
		MaxGPUs: &quota,
	})
	fmt.Printf("start %s with %d GPUs on %d nodes (%s)\n", size.JobID, size.GPUs, size.Nodes, size.Reason)

	// ... start the job, and call this when it ends
	duration := 5400.0
	if err := client.Finished("job-7", &duration); err != nil {
		log.Printf("could not report job-7: %v", err)
	}
}
